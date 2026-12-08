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

from .tok import APPEND, ASST, BOS, BYTES, CAP, END, EOT, ERR, HARNESS_ONLY, LOAD, LS, OPS, PAD, READ, RES, SEP, THINK, USER, VOCAB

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
    return not any(255 < t < VOCAB and not (t == CAP and len(tok)) for t in toks)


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
        from .wiki import fetch_live_wikipedia, slugify
        if name in self._mem or name in self.set_dir:
            return name
        sl = slugify(name)
        if sl and (sl in self._mem or sl in self.set_dir):
            return sl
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

    def __init__(self, fs, sets=None, tok=BYTES, bos=True, max_gen=384, max_calls=6, max_think=256):
        self.fs, self.tok, self.max_gen, self.max_calls, self.max_think = fs, tok, max_gen, max_calls, max_think
        self.sets = {} if sets is None else sets  # name -> memory set, for <load>
        self.loaded, self.pending = set(), []     # names already loaded; sets waiting to be added
        self.forced = deque([BOS] if bos else [])
        self.turn_done, self.truncated = True, False
        self.answer, self.calls, self._call, self._n = [], [], None, 0
        self.think_blocks, self._think = [], None
        self.events = []  # chronological turn trace: ("thought", chain, phase) | ("think", toks) | ("call", call_tuple)
        self.prior_answers = []  # completed prior assistant answers (for cross-turn loop guard)

    @property
    def idle(self):
        return self.turn_done and not self.forced

    def user(self, prompt):
        self.forced.extend([USER] + self.tok.enc(prompt) + [ASST])
        self.turn_done, self.truncated = False, False
        self.answer, self.calls, self._call, self._n = [], [], None, 0
        self.think_blocks, self._think = [], None
        self.events = []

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
            if self._think is not None:
                self.think_blocks.append(self._think)
                self._think = None
            if self.answer:
                self.prior_answers.append(list(self.answer))
                if len(self.prior_answers) > 8:
                    self.prior_answers.pop(0)
            self.turn_done = True
        elif self._think is not None:
            if guess == END or len(self._think) >= self.max_think:
                self.think_blocks.append(self._think)
                self._think = None
                guess = END
            elif guess != THINK:
                self._think.append(guess)
        elif self._call is None:
            if guess == THINK:
                self._think = []
                self.events.append(("think", self._think))
            elif guess in OPS:
                self._call = [guess]
            elif guess != END:
                self.answer.append(guess)
        elif guess == END:
            op, args = self._call[0], self._call[1:]
            if op == LOAD:
                ok, text, new = load_set(self.sets, self.loaded, args, self.tok)
                if new:
                    self.pending.append(self.sets[new])
            else:
                ok, text = execute(self.fs, op, args, self.tok)
            call_rec = (op, args, ok, text)
            self.calls.append(call_rec)
            self.events.append(("call", call_rec))
            self.forced.extend([RES if ok else ERR] + self.tok.enc(text) + [END])
            self._call = None
        else:
            self._call.append(guess)
        return guess


def _is_word_tok(t, sym_ids=()):
    return (t >= VOCAB and t not in sym_ids) or 65 <= t <= 90 or 97 <= t <= 122


def _pick_token(row, stream, temp, top_p, min_p, rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram=0):
    """Choose the next token for one stream with optional interactive decoding guards.
    With defaults (temp=0, rep_penalty=1.0, no_repeat_ngram=0, no_repeat_prior_ngram=0) this is exact argmax."""
    in_call = stream._call is not None
    gen = stream._think if stream._think is not None else stream.answer
    tok = getattr(stream, "tok", None)
    sym_ids = getattr(tok, "symbol", ()) if tok is not None else ()
    has_prior = bool(no_repeat_prior_ngram >= 3 and len(gen) >= no_repeat_prior_ngram - 1 and getattr(stream, "prior_answers", ()))
    need_copy = (not in_call and ((rep_penalty > 1.0 and gen) or (no_repeat_ngram >= 2 and len(gen) >= no_repeat_ngram - 1) or has_prior))
    if need_copy:
        row = row.clone()
        if rep_penalty > 1.0 and gen:
            # Penalize recently generated non-digit, non-protocol, non-symbol tokens so prose/thoughts never loop
            # while exact numbers (e.g. "111"), symbol operators (e.g. "->"), and tool/EOT/END tokens remain untouched.
            seen = {t for t in gen[-rep_window:] if not (48 <= t <= 57 or 256 <= t < VOCAB or t in sym_ids)}
            if seen:
                idx = torch.tensor(sorted(seen), device=row.device, dtype=torch.long)
                vals = row[idx]
                row[idx] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        if no_repeat_ngram >= 2 and len(gen) >= no_repeat_ngram - 1:
            n = no_repeat_ngram
            prefix = gen[-(n - 1):]
            # Block any word/letter n-gram (including short letter+punctuation loops like " D: D: D:"),
            # while leaving pure digit/symbol sequences ("2222", "1->7,2->14") and pure punctuation untouched.
            if any(_is_word_tok(t, sym_ids) for t in prefix):
                banned = {gen[j + n - 1] for j in range(len(gen) - n + 1) if gen[j:j + n - 1] == prefix}
                banned = {t for t in banned if t not in (EOT, END, THINK) and t not in OPS}
                if banned:
                    b_idx = torch.tensor(sorted(banned), device=row.device, dtype=torch.long)
                    cand = row.clone()
                    cand[b_idx] = float("-inf")
                    if torch.isfinite(cand).any():
                        row = cand
        if has_prior:
            pn = no_repeat_prior_ngram
            pprefix = gen[-(pn - 1):]
            # Block verbatim multi-word sentence copying from prior assistant turns (breaks induction-head lock-in
            # across turns without ever blocking short answers, digits, protocol/symbol tokens, or quoting user prompts).
            if any(_is_word_tok(t, sym_ids) for t in pprefix):
                pbanned = set()
                for prev in stream.prior_answers:
                    for j in range(len(prev) - pn + 1):
                        if prev[j:j + pn - 1] == pprefix:
                            pbanned.add(prev[j + pn - 1])
                pbanned = {t for t in pbanned if t not in (EOT, END, THINK) and t not in OPS and not (48 <= t <= 57) and t not in sym_ids}
                if pbanned:
                    b_idx = torch.tensor(sorted(pbanned), device=row.device, dtype=torch.long)
                    cand = row.clone()
                    cand[b_idx] = float("-inf")
                    if torch.isfinite(cand).any():
                        row = cand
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


@torch.no_grad()
def run(model, streams, state, on_idle=None, overlay=True, thr=0.5, temp=0.0, max_steps=100_000, thoughts=None,
        top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64, no_repeat_ngram=0, no_repeat_prior_ngram=0):
    """Step the model until every stream is idle. Streams advance in lockstep, one token per step.

    on_idle(i, stream) is called whenever stream i has no turn in progress; it may start the next. A stream it leaves idle
    is fed padding. While the others are fed a run of queued tokens in one call (`SLM.prefill`) it is asked again only after
    the run: an on_idle that leaves an idle stream idle when asked again (`evaluate.closed_loop`'s, once a conversation's
    turns are done) sees the conversations go as they go a token a step.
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
    ban = torch.zeros(VOCAB + model.c.words, device=dev)
    ban[[t for t in range(256, VOCAB) if t in HARNESS_ONLY or (t == CAP and not model.c.words)]] = float("-inf")
    guess = [PAD] * len(streams)
    steps = 0

    def live():  # the sets waiting (one the model just asked for, or one `on_idle` queued) are live from the next token on
        g_s = 1.0 - float(getattr(model.c, "set_decay", 0.0))
        for i, s in enumerate(streams):
            while s.pending:
                if overlay and g_s != 1.0:
                    state["dM"][i].mul_(g_s)
                state["dM"][i] += s.pending.pop(0).to(dev) * overlay
    while steps < max_steps:
        if on_idle:
            for i, s in enumerate(streams):
                if s.idle:
                    on_idle(i, s)
        if all(s.idle for s in streams):
            return
        live()  # (before a run fed in one call, as a token a step has them: until 20 November after it)
        going = [s for s in streams if not s.idle]
        many = min(min(len(s.forced) for s in going) - 1, max_steps - steps)  # tokens every stream still going has queued before its last
        if many > 0 and model.c.fed_once:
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
        recent = state.setdefault("recent", deque(maxlen=2 * model.c.chunk))  # the tokens of the attention window, by position
        recent.append((state["pos"], toks))
        takers = [i for i, s in enumerate(streams) if not s.forced and not s.turn_done]  # the streams that take the model's next token: queued ones need no guess
        need = bool(takers)
        some = need and not temp and len(takers) < len(streams)  # scored for those alone (a stream's guess is read only when it takes one: 19 November, build/es1)
        logits = model.step(torch.tensor(toks, device=dev), state, overlay, thr, said, aimed, head=torch.tensor(takers, device=dev) if some else need)
        spots = torch.stack(aimed)[:, :, 0].transpose(0, 1).tolist() if aimed else None
        for i, passes in enumerate(torch.stack(said)[:, :, 0].transpose(0, 1).tolist() if said else ()):
            chain = [[t for t in item if t >= 0] for item in passes]
            for r, (first, last) in enumerate(spots[i] if spots else ()):
                if first >= 0:  # the pass pointed: its thought is what stands there
                    chain[r] = [row[i] for pos, row in recent if first <= pos <= last]
            chain = [item for item, was in zip(chain, passes) if was[0] >= 0]
            if chain:
                thoughts[i].append(chain)
                streams[i].events.append(("thought", chain, "in_think" if streams[i]._think is not None else "outer"))
        use_guards = rep_penalty > 1.0 or no_repeat_ngram >= 2 or no_repeat_prior_ngram >= 3 or (temp > 0 and (top_p < 1.0 or min_p > 0.0))
        if some and not use_guards:
            for i, g in zip(takers, (logits + ban).argmax(-1).tolist()):
                guess[i] = g
        elif need:
            logits = logits + ban
            if use_guards:
                for row_i, i in enumerate(takers if some else range(len(streams))):
                    if some or i in takers:
                        guess[i] = _pick_token(logits[row_i], streams[i], temp, top_p, min_p, rep_penalty, rep_window, no_repeat_ngram, no_repeat_prior_ngram)
            else:
                guess = (torch.multinomial(torch.softmax(logits / temp, -1), 1)[:, 0] if temp else logits.argmax(-1)).tolist()


class Session:
    """One live conversation: the tool sandbox plus the model's memory state (KV window + overlay)."""

    def __init__(self, model, fs, sets=None, state=None, thr=0.5, temp=0.0, max_gen=512, max_think=256,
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
