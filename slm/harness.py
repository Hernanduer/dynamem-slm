"""The harness: file tools, memory sets, the tool-call parser, and the loop that drives the model.

`execute` and `load_set` are the single implementation of the tools. tasks.py records training
traces through them and `run` calls them at inference, so the model is trained on exactly the
behaviour it meets.

Wire format of one assistant turn (every <...> is a single token):

    <user>PROMPT<asst> { <op>ARG[<sep>CONTENT]<end> <res|err>TEXT<end> }* ANSWER<eot>

A memory set is the overlay a blank model writes after reading a fact sheet (`ingest`). The model
asks for one by name with <load>NAME<end>; the harness adds it to that conversation's overlay.
"""
import os
import re
from collections import deque

import torch

from .cache import compact_sparse_entries
from .tok import APPEND, ASST, BOS, BYTES, CAP, END, EOT, ERR, HARNESS_ONLY, LOAD, LS, OPS, PAD, READ, RES, SEP, SPECIAL, THINK, USER, VOCAB

_PROTO_TAG_STRS = tuple(SPECIAL.values()) + ("</think>", "</end>")

NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,31}\Z")
MAX_FILE = 4096    # bytes a file may hold
MAX_RESULT = 280   # characters of tool output shown to the model (D274: accommodates grounded <load> leads)


class ToolError(Exception):
    pass


class MemFS:
    """In-memory file store, used for training traces and evaluation."""

    def __init__(self, files=None):
        self.files = dict(files or {})

    def read(self, name):
        if name not in self.files:
            raise ToolError("no file")
        return self.files[name]

    def write(self, name, text):
        self.files[name] = text

    def ls(self):
        return sorted(self.files)


class DirFS:
    """A flat directory on disk. `execute` validates names, so nothing outside root is reachable."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _path(self, name):
        path = os.path.join(self.root, name)
        if os.path.islink(path):
            raise ToolError("no file")
        return path

    def read(self, name):
        path = self._path(name)
        if not os.path.isfile(path):
            raise ToolError("no file")
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read(MAX_FILE)

    def write(self, name, text):
        with open(self._path(name), "w", encoding="utf-8") as f:
            f.write(text)

    def ls(self):
        paths = ((n, os.path.join(self.root, n)) for n in os.listdir(self.root))
        return sorted(n for n, p in paths if NAME_RE.match(n) and os.path.isfile(p) and not os.path.islink(p))


def is_text(toks, tok):
    """Whether the tokens are plain text in vocabulary `tok`: no protocol tokens among them."""
    allow_cap = bool(len(tok)) and not getattr(tok, "is_unigram", False)
    return not any(255 < t < VOCAB and not (t == CAP and allow_cap) for t in toks)


def execute(fs, op, args, tok=BYTES):
    """Run one tool call. `args` are the tokens between the opcode and <end>, in vocabulary `tok`.
    Returns (ok, text)."""
    try:
        cut = args.index(SEP) if SEP in args else None
        path, body = (args, None) if cut is None else (args[:cut], args[cut + 1:])
        if not is_text(path + (body or []), tok):
            raise ToolError("bad args")
        if op == LS:
            if args:
                raise ToolError("bad args")
            return True, " ".join(fs.ls())[:MAX_RESULT]
        name = tok.dec(path)
        if not NAME_RE.match(name):
            raise ToolError("bad name")
        if op == READ:
            if body is not None:
                raise ToolError("bad args")
            return True, fs.read(name)[:MAX_RESULT]
        if body is None:
            raise ToolError("bad args")
        text = tok.dec(body)
        if op == APPEND:  # appends a line
            try:
                old = fs.read(name)
            except ToolError:
                old = ""
            text = f"{old}\n{text}" if old else text
        if len(text.encode("utf-8")) > MAX_FILE:
            raise ToolError("too big")
        fs.write(name, text)
        return True, "ok"
    except ToolError as e:
        return False, str(e)
    except OSError:
        return False, "io error"


def load_set(sets, loaded, args, tok=BYTES):
    """<load>NAME. -> (ok, text, name if the set was not loaded before, else None).
    Supports optional `resolve()` and `get_lead()` hooks on `sets` (`WikiSetStore` / `SetDir`, D274),
    returning `<res>ok: <lead><end>` when a grounded lead is available and bare `<res>ok<end>` otherwise."""
    if not is_text(args, tok):
        return False, "bad args", None
    name = tok.dec(args).strip()
    if not name:
        return False, "bad args", None
    resolved = sets.resolve(name) if hasattr(sets, "resolve") else (name if name in sets else None)
    if resolved is None:
        return False, "no set", None
    new = resolved not in loaded
    loaded.add(resolved)
    lead = sets.get_lead(resolved) if hasattr(sets, "get_lead") else None
    text = f"ok: {lead}"[:MAX_RESULT] if lead else "ok"
    return True, text, resolved if new else None


def pack_set(dM, lead=None):
    """A memory set as it is stored: only the rows that hold anything, four bits a number.
    Rounding that hard loses nothing measurable (a set of 400 facts recalls the same), and it
    makes a full set 128 KB instead of 1 MB. Optional `lead` stores a short grounded summary (D274)."""
    dM = dM.detach().cpu().float()
    rows = dM.abs().sum(1).nonzero()[:, 0]
    scale = max(dM.abs().max().item(), 1e-12) / 7
    q = ((dM[rows] / scale).round().clamp(-7, 7) + 8).to(torch.uint8)
    out = {"shape": tuple(dM.shape), "rows": rows.to(torch.int32), "scale": scale, "nibbles": q[:, 0::2] << 4 | q[:, 1::2]}
    if lead:
        out["lead"] = str(lead)[:MAX_RESULT]
    return out


def unpack_set(packed):
    n = packed["nibbles"]
    out = torch.zeros(packed["shape"])
    out[packed["rows"].long()] = (torch.stack((n >> 4, n & 15), -1).flatten(1).float() - 8) * packed["scale"]
    return out


class SetDir:
    """Memory sets kept as NAME.pt files in one directory."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._leads = {}

    def _path(self, name):
        return os.path.join(self.root, name + ".pt")

    def __contains__(self, name):
        return bool(NAME_RE.match(name)) and os.path.isfile(self._path(name))

    def __getitem__(self, name):
        packed = torch.load(self._path(name), map_location="cpu")
        if isinstance(packed, dict) and "lead" in packed:
            self._leads[name] = packed["lead"]
        return unpack_set(packed)

    def __setitem__(self, name, dM):
        self.save(name, dM)

    def save(self, name, dM, lead=None):
        if not NAME_RE.match(name):
            raise ValueError(f"bad set name: {name!r}")
        torch.save(pack_set(dM, lead=lead), self._path(name))
        if lead:
            self._leads[name] = str(lead)[:MAX_RESULT]
        else:
            self._leads.pop(name, None)

    def get_lead(self, name):
        if name in self._leads:
            return self._leads[name]
        if name not in self:
            return None
        packed = torch.load(self._path(name), map_location="cpu")
        lead = packed.get("lead") if isinstance(packed, dict) else None
        if lead:
            self._leads[name] = lead
        return lead

    def names(self):
        return sorted(n[:-3] for n in os.listdir(self.root) if n.endswith(".pt"))


class WikiSetStore:
    """Grounded `<load>` store backed by `SetDir` + offline `LocalWikiIndex` + optional `--wiki-live` fallback (D274).
    On a Wikipedia hit, ingests the full article into `dM`, caches `sets/<slug>.pt` with its short lead, and returns
    the lead in `<res>ok: <lead><end>` while `Stream` adds the full overlay to `state['dM']`."""

    def __init__(self, model, set_dir, wiki_index=None, live=False, sweeps=8):
        self.model = model
        self.set_dir = set_dir
        self.wiki_index = wiki_index
        self.live = bool(live)
        self.sweeps = int(sweeps)
        self._mem = {}
        self._mem_leads = {}

    @property
    def root(self):
        return getattr(self.set_dir, "root", "")

    def names(self):
        return self.set_dir.names() if hasattr(self.set_dir, "names") else sorted(self._mem)

    def __setitem__(self, name, dM):
        self.set_dir[name] = dM

    def __contains__(self, name):
        return name in self._mem or name in self.set_dir

    def __getitem__(self, name):
        if name in self._mem:
            return self._mem[name]
        return self.set_dir[name]

    def get_lead(self, name):
        if name in self._mem_leads:
            return self._mem_leads[name]
        return self.set_dir.get_lead(name) if hasattr(self.set_dir, "get_lead") else None

    def resolve(self, name):
        """Resolve `name` in order: 1) cached `SetDir`, 2) offline `LocalWikiIndex`, 3) live Wikipedia if `self.live`."""
        from .wiki import fetch_live_wikipedia, is_stopword_query, slugify
        if name in self._mem or name in self.set_dir:
            return name
        sl = slugify(name)
        if sl and (sl in self._mem or sl in self.set_dir):
            return sl
        if is_stopword_query(name):
            return None
        hit = self.wiki_index.lookup(name) if self.wiki_index is not None else None
        if hit is None and self.live:
            hit = fetch_live_wikipedia(name)
        if hit is None:
            return None
        key = hit["slug"] or sl or name
        if not NAME_RE.match(key):
            key = slugify(key)
        if not key or not NAME_RE.match(key):
            return None
        if key not in self.set_dir and key not in self._mem:
            dM = ingest(self.model, hit["body"], sweeps=self.sweeps)
            lead = hit.get("res_lead") or hit.get("lead") or ""
            if hasattr(self.set_dir, "save"):
                self.set_dir.save(key, dM, lead=lead)
            else:
                self._mem[key] = dM
                if lead:
                    self._mem_leads[key] = lead[:MAX_RESULT]
        return key


@torch.no_grad()
def ingest(model, text, sweeps=8):
    """The memory set for a fact sheet: the overlay a blank model writes after reading `text`.

    The text may be any length; it is written a chunk at a time into the one set, `sweeps` times
    over. A set is a fixed-size matrix, though, so the more it is given the less exactly each
    fact comes back; probe.py measures how much one holds."""
    toks = [BOS] + model.tok.enc(text)
    idx = torch.full((1, -(-len(toks) // model.c.chunk) * model.c.chunk), PAD, device=next(model.parameters()).device)
    idx[0, :len(toks)] = torch.tensor(toks)
    return model.write_set(idx, sweeps)[0]


class Stream:
    """One conversation's side of the wire: queues harness tokens, parses what the model emits."""

    def __init__(self, fs, sets=None, tok=BYTES, bos=True, max_gen=4608, max_calls=6, max_think=4096):
        self.fs, self.tok, self.max_gen, self.max_calls, self.max_think = fs, tok, max_gen, max_calls, max_think
        self.sets = {} if sets is None else sets  # name -> memory set, for <load>
        self.loaded, self.pending = set(), []     # names already loaded; sets waiting to be added
        self.forced = deque([BOS] if bos else [])
        self.turn_done, self.truncated, self.proto_bad = True, False, False
        self.answer, self.calls, self._call, self._n = [], [], None, 0
        self.think_blocks, self._think = [], None
        self.events = []  # chronological turn trace: ("thought", chain, phase) | ("think", toks) | ("call", call_tuple)
        self.prior_answers = []  # completed prior assistant answers (for cross-turn loop guard)
        self._prior_ver = 0
        self._prior_ng_cache = None
        self._failed_loads = set()
        self._miss_streak = 0

    @property
    def block_ops(self):
        """True once the turn has exhausted `max_calls` or hit 3 consecutive failed `<load>` misses:
        disallow further tool ops so the model transitions to a text answer instead of looping or truncating blank."""
        return self._think is None and self._call is None and (
            len(self.calls) >= self.max_calls or self._miss_streak >= 3
        )

    @property
    def idle(self):
        return self.turn_done and not self.forced

    def user(self, prompt):
        self.forced.extend([USER] + self.tok.enc(prompt) + [ASST])
        self.turn_done, self.truncated, self.proto_bad = False, False, False
        self.answer, self.calls, self._call, self._n = [], [], None, 0
        self.think_blocks, self._think = [], None
        self.events = []
        self._failed_loads = set()
        self._miss_streak = 0

    def next_token(self, guess):
        """The token to feed the model next: a queued harness token, else the model's own `guess`."""
        if self.forced:
            return self.forced.popleft()
        if self.turn_done:
            return PAD
        self._n += 1
        if self._n > self.max_gen or (self._think is None and guess in OPS and len(self.calls) >= self.max_calls):
            self.truncated, guess = True, EOT
        if guess == EOT:
            if self._think is not None or self._call is not None:
                self.proto_bad = True
            if self._think is not None:
                self.think_blocks.append(self._think)
                self._think = None
            if self.answer:
                self.prior_answers.append(list(self.answer))
                if len(self.prior_answers) > 8:
                    self.prior_answers.pop(0)
                self._prior_ver += 1
                self._prior_ng_cache = None
            self.turn_done = True
        elif self._think is not None:
            if guess == END or len(self._think) >= self.max_think:
                th_dec = self.tok.dec(self._think)
                if (guess == END and not th_dec.strip()) or any(tag in th_dec for tag in _PROTO_TAG_STRS):
                    self.proto_bad = True
                self.think_blocks.append(self._think)
                self._think = None
                guess = END
            elif guess == THINK or guess in OPS or guess in HARNESS_ONLY or guess == SEP:
                self.proto_bad = True
            else:
                self._think.append(guess)
        elif self._call is None:
            if guess == THINK:
                if self.answer or (self.events and self.events[-1][0] == "think"):
                    self.proto_bad = True
                self._think = []
                self.events.append(("think", self._think))
            elif guess in OPS:
                self._call = [guess]
            elif guess == END or guess in HARNESS_ONLY or guess == SEP:
                self.proto_bad = True
            else:
                self.answer.append(guess)
        elif guess == END:
            op, args = self._call[0], self._call[1:]
            if op == LOAD:
                ok, text, new = load_set(self.sets, self.loaded, args, self.tok)
                if new:
                    self.pending.append(self.sets[new])
                if ok:
                    self._miss_streak = 0
                else:
                    slug_norm = self.tok.dec(args).strip().lower()
                    if slug_norm and slug_norm in self._failed_loads:
                        text = "already tried"
                    elif slug_norm:
                        self._failed_loads.add(slug_norm)
                    self._miss_streak += 1
            else:
                ok, text = execute(self.fs, op, args, self.tok)
            call_rec = (op, args, ok, text)
            self.calls.append(call_rec)
            self.events.append(("call", call_rec))
            self.forced.extend([RES if ok else ERR] + self.tok.enc(text) + [END])
            self._call = None
        else:
            if guess in HARNESS_ONLY or guess == THINK:
                self.proto_bad = True
            self._call.append(guess)
        return guess


def _is_word_tok(t, sym_ids=(), lex_min_id=VOCAB):
    return (t >= lex_min_id and t not in sym_ids) or 65 <= t <= 90 or 97 <= t <= 122


def _prior_ngram_index(stream, pn, sym_ids):
    """Build (and cache per `prior_answers` state) an O(1) prefix -> blocked-next-tokens map for cross-turn n-gram guards."""
    prior = stream.prior_answers
    sig = (pn, getattr(stream, "_prior_ver", 0), tuple(id(p) for p in prior), tuple(len(p) for p in prior))
    cache = getattr(stream, "_prior_ng_cache", None)
    if cache is not None and cache[0] == sig:
        return cache[1]
    idx_map = {}
    for prev in prior:
        lim = len(prev) - pn + 1
        if lim <= 0:
            continue
        for j in range(lim):
            nxt = prev[j + pn - 1]
            if nxt not in (EOT, END, THINK) and nxt not in OPS and not (48 <= nxt <= 57) and nxt not in sym_ids:
                key = tuple(prev[j:j + pn - 1])
                s = idx_map.get(key)
                if s is None:
                    idx_map[key] = {nxt}
                else:
                    s.add(nxt)
    stream._prior_ng_cache = (sig, idx_map)
    return idx_map


def _cur_ngram_blocked(stream, gen, n, sym_ids, lex_min_id):
    """Incremental O(1) prefix -> blocked-next-tokens lookup for `no_repeat_ngram` on the current stream buffer."""
    k = n - 1
    L = len(gen)
    if L < k:
        return None
    prefix = gen[-k:]
    if not any(_is_word_tok(t, sym_ids, lex_min_id) for t in prefix):
        return None
    cache = getattr(stream, "_cur_ng_cache", None)
    sig = (id(gen), n, sym_ids, lex_min_id)
    if cache is not None and cache[0] == sig:
        prev_len, first_el, last_el, idx_map = cache[1], cache[2], cache[3], cache[4]
        if L == prev_len and (L == 0 or (gen[0] == first_el and gen[-1] == last_el)):
            return idx_map.get(tuple(prefix))
        if L == prev_len + 1 and (prev_len == 0 or (gen[0] == first_el and gen[prev_len - 1] == last_el)):
            if L >= n:
                nxt = gen[-1]
                if nxt not in (EOT, END, THINK) and nxt not in OPS:
                    key = tuple(gen[-n:-1])
                    s = idx_map.get(key)
                    if s is None:
                        idx_map[key] = {nxt}
                    else:
                        s.add(nxt)
            cache[1] = L
            cache[2] = gen[0]
            cache[3] = gen[-1]
            return idx_map.get(tuple(prefix))
    idx_map = {}
    for j in range(L - k):
        nxt = gen[j + k]
        if nxt not in (EOT, END, THINK) and nxt not in OPS:
            key = tuple(gen[j:j + k])
            s = idx_map.get(key)
            if s is None:
                idx_map[key] = {nxt}
            else:
                s.add(nxt)
    stream._cur_ng_cache = [sig, L, gen[0] if L else -1, gen[-1] if L else -1, idx_map]
    return idx_map.get(tuple(prefix))


def _compute_guards(stream, rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram=0):
    """Return `(seen_rep, banned, pbanned)` sets for one stream (all None when inside a tool call)."""
    if stream._call is not None:
        return None, None, None
    gen = stream._think if stream._think is not None else stream.answer
    if not gen:
        return None, None, None
    tok = getattr(stream, "tok", None)
    sym_ids = getattr(tok, "symbol", ()) if tok is not None else ()
    lex_min_id = getattr(tok, "lex_min_id", VOCAB) if tok is not None else VOCAB
    seen = None
    if rep_penalty > 1.0:
        seen = {t for t in gen[-rep_window:] if not (48 <= t <= 57 or 256 <= t < VOCAB or t in sym_ids)} or None
    banned = _cur_ngram_blocked(stream, gen, no_repeat_ngram, sym_ids, lex_min_id) if no_repeat_ngram >= 2 else None
    pbanned = None
    if no_repeat_prior_ngram >= 3 and len(gen) >= no_repeat_prior_ngram - 1 and getattr(stream, "prior_answers", ()):
        pn = no_repeat_prior_ngram
        pprefix = gen[-(pn - 1):]
        if any(_is_word_tok(t, sym_ids) for t in pprefix):
            pbanned = _prior_ngram_index(stream, pn, sym_ids).get(tuple(pprefix))
    return seen, banned, pbanned


def _pick_degenerate_fallback(row, banned, pbanned):
    """Replay sequential `(banned, pbanned)` guards when combined `-inf` bans wiped out every finite logit."""
    for grp in (banned, pbanned):
        if grp:
            g_idx = torch.tensor(sorted(grp), device=row.device, dtype=torch.long)
            g_saved = row[g_idx].clone()
            row[g_idx] = float("-inf")
            if not torch.isfinite(row).any():
                row[g_idx] = g_saved
    return int(row.argmax(-1).item())


def _pick_token(row, stream, temp, top_p, min_p, rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram=0, _inplace=False):
    """Choose the next token for one stream with optional interactive decoding guards.
    With defaults (temp=0, rep_penalty=1.0, no_repeat_ngram=0, no_repeat_prior_ngram=0) this is exact argmax."""
    seen, banned, pbanned = _compute_guards(stream, rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram)
    if seen or banned or pbanned:
        if not _inplace:
            row = row.clone()
        if seen:
            idx = torch.tensor(sorted(seen), device=row.device, dtype=torch.long)
            vals = row[idx]
            row[idx] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        if banned or pbanned:
            all_ban = (banned | pbanned) if (banned and pbanned) else (banned or pbanned)
            b_idx = torch.tensor(sorted(all_ban), device=row.device, dtype=torch.long)
            saved = row[b_idx].clone()
            row[b_idx] = float("-inf")
            if temp <= 0:
                mv, mi = row.max(-1)
                pick = int(torch.where(torch.isfinite(mv), mi, -1).item())
                if pick >= 0:
                    return pick
                # Degenerate fallback: all logits became -inf under combined ban; replay sequential guards exactly.
                row[b_idx] = saved
                return _pick_degenerate_fallback(row, banned, pbanned)
            if not torch.isfinite(row.max()):
                row[b_idx] = saved
                for grp in (banned, pbanned):
                    if grp:
                        g_idx = torch.tensor(sorted(grp), device=row.device, dtype=torch.long)
                        g_saved = row[g_idx].clone()
                        row[g_idx] = float("-inf")
                        if not torch.isfinite(row).any():
                            row[g_idx] = g_saved
    if temp > 0:
        probs = torch.softmax(row / temp, -1)
        if min_p > 0:
            keep = probs >= min_p * probs.max()
            if keep.any():
                probs = probs * keep
        if 0.0 < top_p < 1.0:
            s_probs, s_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(s_probs, -1)
            drop = (cum - s_probs) >= top_p
            drop[0] = False
            s_probs = s_probs.masked_fill(drop, 0.0)
            probs = torch.zeros_like(probs).scatter_(0, s_idx, s_probs)
        total = probs.sum()
        if total > 0:
            return int(torch.multinomial(probs / total, 1).item())
    return int(row.argmax(-1).item())


def _sel0(x, keep_t):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x if x.ndim == 0 else x.index_select(0, keep_t)
    if isinstance(x, tuple):
        return tuple(_sel0(v, keep_t) for v in x)
    if isinstance(x, list):
        return [_sel0(v, keep_t) for v in x]
    return x


def _compact_state(state, keep_list, dev):
    """Drop finished (idle) streams from inference `state` in place (100% bit-exact for surviving streams)."""
    state.pop("_cg", None)
    B_old = state["dM"].shape[0]
    keep_t = torch.tensor(keep_list, dtype=torch.long, device=dev)
    was_zero = (state.get("_dM_zero_ref") is state["dM"] and state["dM"]._version == 0)
    state.pop("_dM_zero_ref", None)
    if isinstance(state.get("pos"), torch.Tensor):
        state["pos"] = state["pos"].index_select(0, keep_t)
        state["_pos_cpu"] = [state["_pos_cpu"][j] for j in keep_list]
    if "_retro_n_cpu" in state:
        state["_retro_n_cpu"] = [state["_retro_n_cpu"][j] for j in keep_list]
    if "kv" in state and state["kv"] is not None:
        kv_list = state["kv"]
        new_kv = [None] * len(kv_list)
        for bi in range(len(kv_list)):
            if kv_list[bi] is not None:
                new_kv[bi] = kv_list[bi].index_select(0, keep_t)
                kv_list[bi] = None
        state["kv"] = new_kv
    for k in ("dM", "key", "buf", "buf_rag", "retro_kv", "retro_buf", "retro_buf_rag",
              "lex_dM", "lex_buf", "lex_buf_rag", "lex_prev", "lex_pend", "lex_pend_rag", "lex_has",
              "place", "spot", "canon", "turn", "res"):
        if k in state and state[k] is not None:
            if k == "lex_has" and not torch.is_tensor(state[k]):
                continue
            state[k] = _sel0(state[k], keep_t)
    if "_lex_has_any" in state and torch.is_tensor(state.get("lex_has")):
        state["_lex_has_any"] = bool(state["lex_has"].any().item())
    if was_zero:
        state["_dM_zero_ref"] = state["dM"]
    if state.get("near") is not None:
        nr = state["near"]
        state["near"] = [_sel0(nr[i], keep_t) for i in range(5)] + [nr[5]]
    if state.get("deep") or state.get("mid") or state.get("mid_end"):
        old_to_new = keep_t.new_full((B_old,), -1)
        old_to_new.index_copy_(0, keep_t, torch.arange(len(keep_list), device=dev))
        for dkey in ("deep", "mid"):
            if state.get(dkey):
                new_d = {}
                for r, entries in state[dkey].items():
                    kept_e = compact_sparse_entries(entries, old_to_new, has_fend=False)
                    if kept_e:
                        new_d[r] = kept_e
                state[dkey] = new_d
        if state.get("mid_end"):
            state["mid_end"] = compact_sparse_entries(state["mid_end"], old_to_new, has_fend=True)
    if "recent" in state and state["recent"]:
        state["recent"] = deque(((pos, [row[j] for j in keep_list]) for pos, row in state["recent"]),
                                maxlen=state["recent"].maxlen)
    if "recent_rag" in state and state["recent_rag"]:
        state["recent_rag"] = [state["recent_rag"][j] for j in keep_list]


def _view_slice(x, a, b):
    """Zero-copy contiguous view `[a:b]` along dim 0 for tensors/lists/tuples."""
    if x is None:
        return None
    if torch.is_tensor(x):
        return x if x.ndim == 0 else x[a:b]
    if isinstance(x, tuple):
        return tuple(_view_slice(v, a, b) for v in x)
    if isinstance(x, list):
        return [_view_slice(v, a, b) for v in x]
    return x


def _prefill_aligned(model, streams, state, overlay, dev, want_recent=False, thr=0.5):
    """Prefill variable-length prompts in sorted contiguous zero-copy suffix views, then pack into a single
    ragged per-stream-`pos` state so ALL `B` streams enter their final queued token (`[ASST]`) in lockstep!
    Mutates `state` in place (reordering internal rows into ascending-length `order`) and returns `order`
    so `run()` maps `streams`/`orig_idx` with ZERO final KV copy! 100% bit-exact to `B=1`."""
    B, C = len(streams), model.c.chunk
    prefs = [list(s.forced)[:-1] for s in streams]
    lens = [len(p) for p in prefs]
    order = sorted(range(B), key=lambda i: lens[i])
    if order != list(range(B)):
        _compact_state(state, order, dev)
        if "each" in state:
            state["each"] = state["each"].index_select(0, torch.tensor(order, dtype=torch.long, device=dev))
    base_pos = int(state["pos"])
    tot_passes = state["passes"].clone() if torch.is_tensor(state["passes"]) else state["passes"]
    tot_tokens = state["tokens"].clone() if torch.is_tensor(state["tokens"]) else state["tokens"]
    was_zero_all = (state.get("_dM_zero_ref") is state["dM"] and state["dM"]._version == 0)

    # Group sorted streams by exact prompt length.
    groups = []
    i = 0
    while i < B:
        j = i + 1
        while j < B and lens[order[j]] == lens[order[i]]:
            j += 1
        groups.append((lens[order[i]], j - i))
        i = j

    # Pre-allocated ragged ephemeral buffers (filled per finished group in sorted `order`; ZERO KV clones!).
    out_key_q = out_key_i = out_key_v = None
    out_turn = out_res = None
    out_buf_rag = None
    out_near = None
    out_retro_n = [0] * B if model.mem.retro_d else None
    out_retro_buf = None
    out_lex_has = [False] * B if model.c.lex_ent else None
    out_lex_buf = (torch.full((B, C), PAD, dtype=torch.long, device=dev),
                   torch.zeros(B, C, model.c.d, dtype=model.emb.weight.dtype, device=dev)) if model.c.lex_ent else None
    out_lex_pend = (torch.zeros(B, dtype=torch.bool, device=dev),
                    torch.full((B, C), PAD, dtype=torch.long, device=dev),
                    torch.full((B, C), PAD, dtype=torch.long, device=dev),
                    torch.zeros(B, C, model.c.d, dtype=model.emb.weight.dtype, device=dev)) if model.c.lex_ent else None
    deep_all = {}
    mid_all = {}
    mid_end_all = []

    st_act = state
    act_off = 0
    done_toks = 0
    for g_idx, (target_len, cnt) in enumerate(groups):
        n_act = B - act_off
        delta = target_len - done_toks
        if delta > 0:
            rows = [prefs[order[k]][done_toks:target_len] for k in range(act_off, B)]
            toks_t = torch.tensor(rows, dtype=torch.long, device=dev)
            p0 = st_act["passes"].clone() if torch.is_tensor(st_act["passes"]) else st_act["passes"]
            t0 = st_act["tokens"].clone() if torch.is_tensor(st_act["tokens"]) else st_act["tokens"]
            dm_before = st_act["dM"]
            lex_dm_before = st_act.get("lex_dM")
            lex_prev_before = st_act.get("lex_prev")
            took = model.prefill(toks_t, st_act, overlay) if model.c.fed_once else 0
            for j in range(took, delta):
                model.step(toks_t[:, j], st_act, overlay, thr=thr, head=False)
            tot_passes = tot_passes + (st_act["passes"] - p0)
            tot_tokens = tot_tokens + (st_act["tokens"] - t0)
            done_toks = target_len
            if st_act is not state:
                # Write back any tensors rebound on chunk-end consolidation into master `state[act_off:]`.
                if st_act["dM"] is not dm_before:
                    state["dM"][act_off:] = st_act["dM"]
                    st_act["dM"] = state["dM"][act_off:]
                if model.c.lex_ent:
                    if st_act["lex_dM"] is not lex_dm_before:
                        state["lex_dM"][act_off:] = st_act["lex_dM"]
                        st_act["lex_dM"] = state["lex_dM"][act_off:]
                    if st_act["lex_prev"] is not lex_prev_before:
                        state["lex_prev"][act_off:] = st_act["lex_prev"]
                        st_act["lex_prev"] = state["lex_prev"][act_off:]
                for b_i, kv_i in enumerate(st_act["kv"]):
                    if state["kv"][b_i] is None and kv_i is not None:
                        full_kv = kv_i.new_zeros(B, *kv_i.shape[1:])
                        full_kv[act_off:] = kv_i
                        state["kv"][b_i] = full_kv
                        st_act["kv"][b_i] = full_kv[act_off:]
                for k_opt in ("place", "spot"):
                    if state.get(k_opt) is None and st_act.get(k_opt) is not None:
                        v_opt = st_act[k_opt]
                        full_v = v_opt.new_zeros(B, *v_opt.shape[1:])
                        full_v[act_off:] = v_opt
                        state[k_opt] = full_v
                        st_act[k_opt] = full_v[act_off:]
                if st_act.get("canon") is not None and state.get("canon") is None:
                    state["canon"] = []
                    for ci_b, cb in enumerate(st_act["canon"]):
                        fc = cb.new_zeros(B, *cb.shape[1:])
                        fc[act_off:] = cb
                        state["canon"].append(fc)
                        st_act["canon"][ci_b] = fc[act_off:]
        if not (st_act.get("_dM_zero_ref") is st_act["dM"] and st_act["dM"]._version == 0):
            was_zero_all = False

        # Snapshot ONLY the tiny ephemeral fields for finished group `[act_off : act_off + cnt]`.
        hi = act_off + cnt
        kq_s, kz_s = st_act["key"]
        if out_key_q is None:
            out_key_q = kq_s.new_empty(B, *kq_s.shape[1:])
            if isinstance(kz_s, tuple):
                out_key_i = kz_s[0].new_empty(B, *kz_s[0].shape[1:])
                out_key_v = kz_s[1].new_empty(B, *kz_s[1].shape[1:])
            else:
                out_key_v = kz_s.new_empty(B, *kz_s.shape[1:])
        out_key_q[act_off:hi] = kq_s[:cnt]
        if out_key_i is not None:
            out_key_i[act_off:hi] = kz_s[0][:cnt]
            out_key_v[act_off:hi] = kz_s[1][:cnt]
        else:
            out_key_v[act_off:hi] = kz_s[:cnt]

        if st_act.get("turn") is not None:
            if out_turn is None:
                out_turn = st_act["turn"].new_empty(B)
                out_res = st_act["res"].new_empty(B)
            out_turn[act_off:hi] = st_act["turn"][:cnt]
            out_res[act_off:hi] = st_act["res"][:cnt]

        if overlay and st_act.get("buf"):
            kq_l, kz_l, v_l, g_l = zip(*st_act["buf"])
            kq_c = torch.cat([t[:cnt] for t in kq_l], 1)
            v_c = torch.cat([t[:cnt] for t in v_l], 1)
            g_c = torch.cat([t[:cnt] for t in g_l], 1)
            cl = kq_c.shape[1]
            if out_buf_rag is None:
                if isinstance(kz_l[0], tuple):
                    out_buf_rag = (kq_c.new_zeros(B, C, kq_c.shape[-1]), kz_l[0][0].new_zeros(B, C, kz_l[0][0].shape[-1]),
                                   kz_l[0][1].new_zeros(B, C, kz_l[0][1].shape[-1]), v_c.new_zeros(B, C, v_c.shape[-1]),
                                   g_c.new_zeros(B, C, g_c.shape[-1]))
                else:
                    out_buf_rag = (kq_c.new_zeros(B, C, kq_c.shape[-1]), None, kz_l[0].new_zeros(B, C, kz_l[0].shape[-1]),
                                   v_c.new_zeros(B, C, v_c.shape[-1]), g_c.new_zeros(B, C, g_c.shape[-1]))
            out_buf_rag[0][act_off:hi, :cl] = kq_c
            if out_buf_rag[1] is not None:
                out_buf_rag[1][act_off:hi, :cl] = torch.cat([z[0][:cnt].to(out_buf_rag[1].dtype) for z in kz_l], 1)
                out_buf_rag[2][act_off:hi, :cl] = torch.cat([z[1][:cnt] for z in kz_l], 1)
            else:
                out_buf_rag[2][act_off:hi, :cl] = torch.cat([z[:cnt] for z in kz_l], 1)
            out_buf_rag[3][act_off:hi, :cl] = v_c
            out_buf_rag[4][act_off:hi, :cl] = g_c

        if overlay and model.c.near:
            nr = st_act.get("near")
            if nr is not None and nr[5] > 0:
                nc = nr[5]
                if out_near is None:
                    out_near = [nr[0].new_zeros(B, C, nr[0].shape[-1]), nr[1].new_zeros(B, C, nr[1].shape[-1]),
                                nr[2].new_zeros(B, C, 1), nr[3].new_zeros(B, C, nr[3].shape[-1]),
                                nr[4].new_zeros(B, nr[4].shape[-1]), None]
                for j in range(4):
                    out_near[j][act_off:hi, :nc] = nr[j][:cnt, :nc].to(out_near[j].dtype)
                out_near[4][act_off:hi] = nr[4][:cnt]

        if model.mem.retro_d:
            for k in range(act_off, hi):
                out_retro_n[k] = st_act["retro_n"]
            if st_act.get("retro_buf"):
                hs, vs, rs = zip(*st_act["retro_buf"])
                hc = torch.cat([t[:cnt] for t in hs], 1)
                vc = torch.cat([t[:cnt] for t in vs], 1)
                rc = torch.cat([t[:cnt] for t in rs], 1)
                cl = hc.shape[1]
                if out_retro_buf is None:
                    out_retro_buf = (hc.new_zeros(B, C, hc.shape[-1]), vc.new_zeros(B, C, vc.shape[-1]), rc.new_zeros(B, C))
                out_retro_buf[0][act_off:hi, :cl] = hc
                out_retro_buf[1][act_off:hi, :cl] = vc
                out_retro_buf[2][act_off:hi, :cl] = rc

        if model.c.lex_ent:
            if st_act.get("lex_has"):
                for k in range(act_off, hi):
                    out_lex_has[k] = True
            if st_act.get("lex_buf"):
                ts_l, xs_l = zip(*st_act["lex_buf"])
                tc = torch.cat([t[:cnt] for t in ts_l], 1)
                xc = torch.cat([t[:cnt] for t in xs_l], 1)
                cl = tc.shape[1]
                out_lex_buf[0][act_off:hi, :cl] = tc
                out_lex_buf[1][act_off:hi, :cl] = xc
            lp = st_act.get("lex_pend")
            if lp is not None:
                out_lex_pend[0][act_off:hi] = True
                out_lex_pend[1][act_off:hi] = lp[0][:cnt]
                out_lex_pend[2][act_off:hi] = lp[1][:cnt]
                out_lex_pend[3][act_off:hi] = lp[2][:cnt]

        for dkey, dst_all in (("deep", deep_all), ("mid", mid_all)):
            if st_act.get(dkey):
                for r, entries in st_act[dkey].items():
                    for rows_d, slot_d, mine_d in entries:
                        hit = rows_d < cnt
                        if hit.any():
                            s_hit = slot_d[hit] if torch.is_tensor(slot_d) else torch.full((int(hit.sum()),), slot_d, dtype=torch.long, device=dev)
                            dst_all.setdefault(r, []).append((rows_d[hit] + act_off, s_hit, [m[hit] for m in mine_d]))
        if st_act.get("mid_end"):
            for rows_d, slot_d, fend_d, mine_d in st_act["mid_end"]:
                hit = rows_d < cnt
                if hit.any():
                    s_hit = slot_d[hit] if torch.is_tensor(slot_d) else torch.full((int(hit.sum()),), slot_d, dtype=torch.long, device=dev)
                    mid_end_all.append((rows_d[hit] + act_off, s_hit, fend_d[hit], [m[hit] for m in mine_d]))

        # Advance `st_act` to ZERO-COPY contiguous view `[hi : B]` of master `state`!
        if cnt < n_act:
            next_st = {
                "pos": st_act["pos"],
                "passes": torch.zeros((), dtype=torch.long, device=dev),
                "tokens": torch.zeros((), dtype=torch.long, device=dev),
                "kv": [None if kvi is None else kvi[cnt:] for kvi in st_act["kv"]],
                "dM": st_act["dM"][cnt:],
                "key": _view_slice(st_act["key"], cnt, n_act),
                "buf": _view_slice(st_act["buf"], cnt, n_act),
                "deep": {},
            }
            if st_act.get("_dM_zero_ref") is st_act["dM"] and st_act["dM"]._version == 0:
                next_st["_dM_zero_ref"] = next_st["dM"]
            for k_v in ("place", "spot", "canon", "turn", "res", "each", "retro_kv", "retro_buf",
                        "lex_dM", "lex_prev", "lex_buf", "lex_pend"):
                if k_v in st_act:
                    next_st[k_v] = _view_slice(st_act[k_v], cnt, n_act)
            for k_s in ("retro_n", "retro_pos", "lex_has"):
                if k_s in st_act:
                    next_st[k_s] = st_act[k_s]
            nr = st_act.get("near")
            next_st["near"] = None if nr is None else ([nr[j][cnt:] for j in range(5)] + [nr[5]])
            for dkey in ("deep", "mid"):
                if st_act.get(dkey):
                    nd = {}
                    for r, entries in st_act[dkey].items():
                        kept_e = []
                        for rows_d, slot_d, mine_d in entries:
                            hit = rows_d >= cnt
                            if hit.any():
                                s_k = slot_d[hit] if torch.is_tensor(slot_d) else slot_d
                                kept_e.append((rows_d[hit] - cnt, s_k, [m[hit] for m in mine_d]))
                        if kept_e:
                            nd[r] = kept_e
                    next_st[dkey] = nd
            if st_act.get("mid_end"):
                nme = []
                for rows_d, slot_d, fend_d, mine_d in st_act["mid_end"]:
                    hit = rows_d >= cnt
                    if hit.any():
                        s_k = slot_d[hit] if torch.is_tensor(slot_d) else slot_d
                        nme.append((rows_d[hit] - cnt, s_k, fend_d[hit], [m[hit] for m in mine_d]))
                next_st["mid_end"] = nme
            st_act = next_st
        act_off = hi

    # Pop the prefilled prompt prefix from every stream's `forced` queue (leaving `[ASST]`).
    for oi in order:
        s = streams[oi]
        for _ in range(lens[oi]):
            s.forced.popleft()

    # Finalize master `state` in sorted `order` (zero KV/place/spot/dM copies!).
    pos_cpu = [base_pos + lens[oi] for oi in order]
    state["pos"] = torch.tensor(pos_cpu, dtype=torch.long, device=dev)
    state["_pos_cpu"] = pos_cpu
    if torch.is_tensor(state["passes"]):
        state["passes"].copy_(tot_passes)
    else:
        state["passes"] = tot_passes
    if torch.is_tensor(state["tokens"]):
        state["tokens"].copy_(tot_tokens)
    else:
        state["tokens"] = tot_tokens
    if was_zero_all:
        state["_dM_zero_ref"] = state["dM"]
    else:
        state.pop("_dM_zero_ref", None)
    state["key"] = (out_key_q, (out_key_i, out_key_v) if out_key_i is not None else out_key_v)
    state["buf"] = []
    if out_buf_rag is not None:
        state["buf_rag"] = out_buf_rag
    if out_near is not None:
        state["near"] = out_near
    else:
        state.pop("near", None)
    if out_turn is not None:
        state["turn"], state["res"] = out_turn, out_res
    if model.mem.retro_d:
        state["_retro_n_cpu"] = out_retro_n
        state["retro_buf"] = []
        if out_retro_buf is not None:
            state["retro_buf_rag"] = out_retro_buf
    if model.c.lex_ent:
        state["lex_has"] = torch.tensor(out_lex_has, dtype=torch.bool, device=dev)
        state["_lex_has_any"] = any(out_lex_has)
        state["lex_buf"] = []
        state["lex_pend"] = None
        state["lex_buf_rag"] = out_lex_buf
        state["lex_pend_rag"] = out_lex_pend
    state["deep"] = deep_all
    if mid_all or "mid" in state:
        state["mid"] = mid_all
    if mid_end_all or "mid_end" in state:
        state["mid_end"] = mid_end_all

    if want_recent:
        rr = [deque(maxlen=2 * C) for _ in range(B)]
        for rank, oi in enumerate(order):
            p = prefs[oi]
            start_j = max(0, len(p) - 2 * C)
            for j in range(start_j, len(p)):
                rr[rank].append((base_pos + j, p[j]))
        state["recent_rag"] = rr
    return order


@torch.no_grad()
def run(model, streams, state, on_idle=None, overlay=True, thr=0.5, temp=0.0, max_steps=100_000, thoughts=None,
        top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64, no_repeat_ngram=0, no_repeat_prior_ngram=0,
        compact=False, align=False):
    """Step the model until every stream is idle. Streams advance in lockstep, one token per step.

    on_idle(i, stream) is called whenever stream i has no turn in progress; it may start the next. A stream it leaves idle
    is fed padding. While the others are fed a run of queued tokens in one call (`SLM.prefill`) it is asked again only after
    the run: an on_idle that leaves an idle stream idle when asked again (`evaluate.closed_loop`'s, once a conversation's
    turns are done) sees the conversations go as they go a token a step.
    compact: when True and `on_idle is None`, drops finished idle streams out of `state` as soon as >=25% (or >=4) finish,
    avoiding wasted PAD compute on long straggler `<think>` waves (note: mutates `state`'s batch dimension).
    align: when True and `on_idle is None`, prefills variable-length prompts in sorted suffix batches into a per-stream-`pos`
    ragged state so all streams hit `[ASST]` together on step 0 (eliminates serial 100-pass deep loops; 100% bit-exact).
    thr is the halt threshold: a token stops looping once the gate's stop probability exceeds it.
    temp 0 takes the likeliest token every time; above 0 it samples at that temperature, which
    suits open-ended text such as stories and hurts exact work such as tool calls.
    overlay=False switches the overlay off: nothing is written to it and loaded sets are dropped.
    thoughts: a list per stream that collects the chains of thought the model says on the way (a
    model that reads its thoughts back, `Config.feed`): for each token it thought about, the
    tokens each pass said, or, where the pass pointed at a stretch of the conversation
    (`Config.point`), the tokens that stand there.
    """
    dev = next(model.parameters()).device
    ban_cap = (not model.c.words) or getattr(model.tok, "is_unigram", False)
    ban_list = tuple(t for t in range(256, VOCAB) if t in HARNESS_ONLY or (t == CAP and ban_cap))
    ban_idx = torch.tensor(ban_list, dtype=torch.long, device=dev)
    ops_idx = torch.tensor(sorted(OPS), dtype=torch.long, device=dev)
    streams = list(streams)
    orig_idx = list(range(len(streams)))
    orig_each = state.get("each") if ((compact or align) and on_idle is None) else None
    guess = [PAD] * len(streams)
    steps = 0
    is_cuda = dev.type == "cuda"
    tok_buf = torch.empty((len(streams),), dtype=torch.long, device=dev)
    tok_cpu = torch.empty((len(streams),), dtype=torch.long, pin_memory=is_cuda) if is_cuda else None
    use_guards = rep_penalty > 1.0 or no_repeat_ngram >= 2 or no_repeat_prior_ngram >= 3 or (temp > 0 and (top_p < 1.0 or min_p > 0.0))
    g_s = 1.0 - float(getattr(model.c, "set_decay", 0.0))

    def live():  # the sets waiting (one the model just asked for, or one `on_idle` queued) are live from the next token on
        for i, s in enumerate(streams):
            if s.pending:
                while s.pending:
                    if overlay and g_s != 1.0:
                        state["dM"][i].mul_(g_s)
                    state["dM"][i] += s.pending.pop(0).to(dev) * overlay

    if (align and on_idle is None and len(streams) > 1
            and not isinstance(state.get("pos"), torch.Tensor)
            and all(not s.idle and len(s.forced) >= 2 for s in streams)
            and len({len(s.forced) for s in streams}) > 1):
        live()
        ord_p = _prefill_aligned(model, streams, state, overlay, dev, want_recent=(thoughts is not None))
        if ord_p != orig_idx:
            streams = [streams[i] for i in ord_p]
            guess = [guess[i] for i in ord_p]
            orig_idx = [orig_idx[i] for i in ord_p]

    while steps < max_steps:
        if on_idle:
            for i, s in enumerate(streams):
                if s.idle:
                    on_idle(i, s)
        if all(s.idle for s in streams):
            if orig_each is not None and "each" in state and state["each"] is not orig_each:
                for cur_i, oi in enumerate(orig_idx):
                    orig_each[oi] = state["each"][cur_i]
                state["each"] = orig_each
            return
        if compact and on_idle is None and len(streams) > 1:
            alive = [i for i, s in enumerate(streams) if not s.idle]
            n_dead = len(streams) - len(alive)
            do_compact = (
                (len(alive) <= len(streams) // 2 and len(streams) >= 8)
                if dev.type == "cuda"
                else (n_dead >= 4 or (n_dead > 0 and len(alive) <= len(streams) // 2))
            )
            if do_compact and alive:
                if orig_each is not None and "each" in state:
                    for cur_i, oi in enumerate(orig_idx):
                        orig_each[oi] = state["each"][cur_i]
                    state["each"] = state["each"].index_select(0, torch.tensor(alive, dtype=torch.long, device=dev))
                _compact_state(state, alive, dev)
                streams = [streams[i] for i in alive]
                guess = [guess[i] for i in alive]
                orig_idx = [orig_idx[i] for i in alive]
                tok_buf = torch.empty((len(streams),), dtype=torch.long, device=dev)
                tok_cpu = torch.empty((len(streams),), dtype=torch.long, pin_memory=is_cuda) if is_cuda else None
        live()  # (before a run fed in one call, as a token a step has them: until 20 November after it)
        going = [s for s in streams if not s.idle]
        many = min(min(len(s.forced) for s in going) - 1, max_steps - steps)  # tokens every stream still going has queued before its last
        is_rag = isinstance(state["pos"], torch.Tensor)
        if many > 0 and model.c.fed_once and not is_rag:
            # A run of them in one call (`SLM.prefill`), where a token a step took them with no stream taking the model's next
            # token and no thought said (they run pass 0 alone): the same tokens, the same state to rounding. An idle stream is fed
            # padding, as `Stream.next_token` feeds it. Until 20 November the run was taken over the idle streams too, which
            # have nothing queued: once one conversation had ended no run was fed in one call (a review of that day, part 1).
            rows = [list(s.forced)[:many] if not s.idle else [PAD] * many for s in streams]
            pos = state["pos"]
            took = model.prefill(torch.tensor(rows, device=dev), state, overlay)
            if took:
                recent = state.setdefault("recent", deque(maxlen=2 * model.c.chunk))
                for j in range(took):
                    recent.append((pos + j, [row[j] for row in rows]))
                    for s in going:
                        s.forced.popleft()
                steps += took
                continue
        steps += 1
        toks = [s.next_token(g) for s, g in zip(streams, guess)]
        live()  # (a set the model just asked for is live from this token on)
        said, aimed = (None, None) if thoughts is None else ([], [])
        if is_rag:
            if thoughts is not None:
                rr = state.setdefault("recent_rag", [deque(maxlen=2 * model.c.chunk) for _ in streams])
                for i, (p_i, t_i) in enumerate(zip(state["_pos_cpu"], toks)):
                    rr[i].append((p_i, t_i))
        elif thoughts is not None:
            recent = state.setdefault("recent", deque(maxlen=2 * model.c.chunk))  # the tokens of the attention window, by position
            recent.append((state["pos"], toks))
        takers = [i for i, s in enumerate(streams) if not s.forced and not s.turn_done]  # the streams that take the model's next token: queued ones need no guess
        need = bool(takers)
        some = need and not temp and len(takers) < len(streams)  # scored for those alone (a stream's guess is read only when it takes one: 19 November, build/es1)

        # Single-sync fused CUDA-Graph greedy pick path for B == 1 interactive decode (`temp == 0`):
        # packs [tok, pos, n, c, rep_ids, ban_ids] into ONE pinned H2D copy and reads [flags, next_tok, ok] in ONE D2H sync!
        pick_arg = None
        seen_0 = banned_0 = pbanned_0 = None
        if is_cuda and need and not temp and not is_rag and len(streams) == 1:
            if use_guards:
                seen_0, banned_0, pbanned_0 = _compute_guards(streams[0], rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram)
            rep_ids_0 = tuple(seen_0) if seen_0 else ()
            all_ban_0 = tuple((banned_0 | pbanned_0) if (banned_0 and pbanned_0) else (banned_0 or pbanned_0 or ()))
            ban_0 = ban_list + tuple(sorted(OPS)) if streams[0].block_ops else ban_list
            if len(rep_ids_0) <= 256 and len(ban_0) <= 32 and len(all_ban_0) <= 128:
                pick_arg = (toks[0], rep_ids_0, ban_0, all_ban_0, rep_penalty)

        if pick_arg is not None:
            logits, pick_tok = model.step(
                tok_buf, state, overlay, thr, said, aimed,
                head=True, pad_thoughts=False, reuse_logits=True, pick=pick_arg,
            )
        else:
            if tok_cpu is not None:
                for i_t, v_t in enumerate(toks):
                    tok_cpu[i_t] = v_t
                tok_buf.copy_(tok_cpu, non_blocking=True)
            else:
                tok_buf = torch.tensor(toks, dtype=torch.long, device=dev)
            logits = model.step(
                tok_buf, state, overlay, thr, said, aimed,
                head=torch.tensor(takers, device=dev) if some else need, pad_thoughts=False, reuse_logits=True,
            )
            pick_tok = -1
        spots = torch.stack(aimed)[:, :, 0].transpose(0, 1).tolist() if aimed else None
        for i, passes in enumerate(torch.stack(said)[:, :, 0].transpose(0, 1).tolist() if said else ()):
            chain = [[t for t in item if t >= 0] for item in passes]
            for r, (first, last) in enumerate(spots[i] if spots else ()):
                if first >= 0:  # the pass pointed: its thought is what stands there
                    if is_rag:
                        chain[r] = [t_j for pos_j, t_j in state["recent_rag"][i] if first <= pos_j <= last]
                    else:
                        chain[r] = [row[i] for pos, row in recent if first <= pos <= last]
            chain = [item for item, was in zip(chain, passes) if was[0] >= 0]
            if chain:
                thoughts[orig_idx[i]].append(chain)
                streams[i].events.append(("thought", chain, "in_think" if streams[i]._think is not None else "outer"))
        if pick_tok >= 0:
            guess[0] = pick_tok
        elif pick_tok == -2:
            guess[0] = _pick_degenerate_fallback(logits[0], banned_0, pbanned_0)
        elif some and not use_guards:
            logits.index_fill_(-1, ban_idx, float("-inf"))
            for row_i, i in enumerate(takers):
                if streams[i].block_ops:
                    logits[row_i].index_fill_(-1, ops_idx, float("-inf"))
            for i, g in zip(takers, logits.argmax(-1).tolist()):
                guess[i] = g
        elif need:
            logits.index_fill_(-1, ban_idx, float("-inf"))
            for row_i, i in enumerate(takers if some else range(len(streams))):
                if (some or i in takers) and streams[i].block_ops:
                    logits[row_i].index_fill_(-1, ops_idx, float("-inf"))
            if use_guards:
                for row_i, i in enumerate(takers if some else range(len(streams))):
                    if some or i in takers:
                        guess[i] = _pick_token(logits[row_i], streams[i], temp, top_p, min_p, rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram, _inplace=True)
            else:
                guess = (torch.multinomial(torch.softmax(logits / temp, -1), 1)[:, 0] if temp else logits.argmax(-1)).tolist()


class Session:
    """One live conversation: the tool sandbox plus the model's memory state (KV window + overlay)."""

    def __init__(self, model, fs, sets=None, state=None, thr=0.5, temp=0.0, max_gen=5120, max_think=4096,
                 top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64, no_repeat_ngram=0, no_repeat_prior_ngram=0):
        self.model, self.fs, self.thr, self.temp = model, fs, thr, temp
        self.top_p, self.min_p = top_p, min_p
        self.rep_penalty, self.rep_window, self.no_repeat_ngram = rep_penalty, rep_window, no_repeat_ngram
        self.no_repeat_prior_ngram = no_repeat_prior_ngram
        self.stream = Stream(fs, sets, model.tok, bos=state is None, max_gen=max_gen, max_think=max_think)
        self.state = state or model.init_state(1, next(model.parameters()).device)
        self.think_blocks = []

    def send(self, prompt):
        """Returns (answer text, [(op, args, ok, result text), ...])."""
        self.stream.user(prompt)
        self.thoughts = []  # the chains of thought said during this turn (see `run`)
        run(self.model, [self.stream], self.state, thr=self.thr, temp=self.temp, thoughts=[self.thoughts],
            top_p=self.top_p, min_p=self.min_p, rep_penalty=self.rep_penalty,
            rep_window=self.rep_window, no_repeat_ngram=self.no_repeat_ngram,
            no_repeat_prior_ngram=self.no_repeat_prior_ngram)
        self.think_blocks = list(self.stream.think_blocks)
        self.events = list(self.stream.events)
        return self.model.tok.dec(self.stream.answer), self.stream.calls
