"""Tests for D304/D306 3-band UTF-8 Byte-Fallback Unigram tokenizer, model/LexEnt/swap wiring,
tasks.py compatibility, and WikiSetStore/LocalWikiIndex stopword <load> guard."""
import pickle
import random
import sqlite3
import tempfile
from pathlib import Path

import pytest
import torch

from slm.harness import DirFS, SetDir, WikiSetStore, is_text
from slm.model import Config, SLM, hash_id, load, save
from slm.swap import draw, standing
from slm import tasks as T
from slm.tok import ASST, BOS, CAP, END, EOT, LOAD, PAD, THINK, USER, VOCAB, Vocab
from slm.wiki import LocalWikiIndex, is_stopword_query


def _make_test_unigram(use_cpp=True):
    """Build a small, valid 3-band UTF-8 Unigram Vocab covering ASCII, accents, clitics, ops, and CJK."""
    band0 = [
        (b"->", -3.0),
        (b"...", -3.5),
        (b"==", -3.6),
        (b"'s", -2.5),
        (b"'t", -2.6),
        (b"'re", -3.2),
        (b"\xe2\x80\x99t", -3.4),
        (b"\n\n", -2.8),
        (b"  ", -3.1),
        (b"    ", -3.3),
        (b"\xe2\x80\x9c", -3.7),  # “
        (b"\xe2\x80\x9d", -3.7),  # ”
        (b"\xe2\x80\x94", -3.8),  # —
        (b"\xe2\x86\x92", -4.0),  # →
        (b"\xe4\xbd\xa0\xe5\xa5\xbd", -4.2),  # 你好
    ]
    band1 = [
        (b"ing", -2.4),
        (b"ed", -2.5),
        (b"er", -2.7),
        (b"ly", -2.9),
        (b"tion", -3.0),
        (b"in", -3.1),  # intentionally same bytes as Band 2 `▁in` to test hash_key distinctness!
        (b"txt", -3.8),
        (b"ax", -4.0),
        (b"bl", -4.1),
        (b"or", -3.5),
        (b"en", -3.4),
        (b"es", -3.2),
    ]
    # Band 2: all 52 ASCII letters + common words + capitalized names + accented word
    b2_words = [
        (b"the", -1.5), (b"in", -1.8), (b"is", -1.9), (b"and", -2.0), (b"to", -2.1),
        (b"of", -2.2), (b"a", -2.3), (b"cat", -2.8), (b"dog", -2.9), (b"blue", -3.0),
        (b"red", -3.0), (b"green", -3.1), (b"key", -3.1), (b"box", -3.2), (b"bag", -3.2),
        (b"hello", -3.3), (b"world", -3.3), (b"don", -3.4), (b"worry", -3.5),
        (b"walk", -3.5), (b"Marcus", -3.6), (b"Alice", -3.6), (b"Paris", -3.7),
        (b"The", -2.4), (b"Hello", -3.4), (b"Where", -3.5), (b"caf\xc3\xa9", -4.0),
        (b"yes", -3.1), (b"no", -3.1), (b"nothing", -3.5), (b"ok", -3.2),
        (b"color", -3.4), (b"name", -3.3), (b"live", -3.6), (b"lives", -3.7),
        (b"does", -3.3), (b"where", -3.4), (b"what", -3.1), (b"put", -3.3),
        (b"box", None),  # skipped duplicate check below
    ]
    seen = set()
    band2 = []
    for p, sc in b2_words:
        if sc is None or p in seen:
            continue
        seen.add(p)
        band2.append((p, sc))
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
        b = ch.encode("ascii")
        if b not in seen:
            seen.add(b)
            band2.append((b, -6.0))
    pieces = [p for p, _ in band0] + [p for p, _ in band1] + [p for p, _ in band2]
    scores = [s for _, s in band0] + [s for _, s in band1] + [s for _, s in band2]
    lex_min = VOCAB + len(band0)
    word_min = lex_min + len(band1)
    return Vocab.unigram(pieces, scores, lex_min, word_min, use_cpp=use_cpp)


def test_unigram_roundtrip_and_cpp_python_parity():
    t_cpp = _make_test_unigram(use_cpp=True)
    t_py = _make_test_unigram(use_cpp=False)
    cases = [
        "",
        " ",
        "   ",
        "\n\n\n",
        "    indented\n    line\r\nnext",
        "Marcus lives in Paris. Where does Marcus live?",
        "The cat walked quickly -> dog's bone.",
        "don't worry, it's a.txt and a. txt and a.  txt!",
        "O'Brien don’t say “hello”—wait... what?!",
        "x2cat 3rd 4+4 22/11 3.14159 100% $50 2026-12-13",
        "café is naïve; Éclair and München and Señor!",
        "Math: α + β → ∑∫∞ ≠ ≤ ≥; CJK: 你好世界; Emoji: 🚀🐶✨",
        "a\x00b embedded nul test",
        "Zorblax and Zorblax.",
    ]
    # Plus random fuzzed ASCII/UTF-8 strings
    rng = random.Random(1234)
    alphabet = list("abcdeXYZ012349 .,!?'\"()-+*/\n\t->éü—”“α你🚀")
    for _ in range(100):
        cases.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 80))))

    for s in cases:
        ids_cpp = t_cpp.enc(s)
        ids_py = t_py.enc(s)
        assert ids_cpp == ids_py, f"C++ vs Py mismatch on {s!r}: {ids_cpp} != {ids_py}"
        assert t_cpp.dec(ids_cpp) == s, f"Roundtrip failed on {s!r}"
        assert CAP not in ids_cpp, f"CAP unexpectedly emitted on {s!r}"

    # Verify exact 1-digit splitting: every ASCII digit 0..9 encodes as raw byte 48..57
    for s_num in ("4+4", "22/11", "2026", "0123456789"):
        ids = t_cpp.enc(s_num)
        for ch in s_num:
            if ch.isdigit():
                assert ord(ch) in ids
        assert not any(t >= VOCAB and any(48 <= b <= 57 for b in t_cpp.pieces[t - VOCAB]) for t in ids)


def test_unigram_space_invariance_and_bands():
    tok = _make_test_unigram(use_cpp=True)
    # Start-of-turn and mid-sentence words MUST share the exact same Band 2 token ID!
    m0 = tok.enc("Marcus")
    m1 = tok.enc("Where does Marcus live?")
    assert len(m0) == 1 and m0[0] >= tok.word_min_id
    assert m0[0] in m1
    assert tok.enc("Marcus lives in Paris.")[0] == m0[0]

    # Rare multi-subword OOV name shares the exact same subword sequence at start vs mid-sentence!
    z0 = tok.enc("Zorblax")
    z1 = tok.enc("Hello Zorblax")
    assert len(z0) >= 2 and z1[-len(z0):] == z0

    # Band 1 `in` and Band 2 `▁in` have distinct spelling-hash tags!
    b1_idx = [i for i, p in enumerate(tok.pieces) if p == b"in" and VOCAB + i < tok.word_min_id][0]
    b2_idx = [i for i, p in enumerate(tok.pieces) if p == b"in" and VOCAB + i >= tok.word_min_id][0]
    assert tok.hash_key(b1_idx) != tok.hash_key(b2_idx)
    assert hash_id(tok.hash_key(b1_idx), 32) != hash_id(tok.hash_key(b2_idx), 32)

    # Fixed IDs cover Band 0 + Band 1 and leave Band 2 swappable
    fixed = set(tok.fixed_ids())
    assert all(t in fixed for t in range(VOCAB, tok.word_min_id))
    assert all(t not in fixed for t in range(tok.word_min_id, VOCAB + len(tok)))
    assert not is_text([CAP], tok)

    # Pickle + JSON save/load roundtrip
    tok2 = pickle.loads(pickle.dumps(tok))
    assert tok2.enc("Marcus lives in Paris. don't worry!") == tok.enc("Marcus lives in Paris. don't worry!")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.utok.json"
        tok.save_file(p)
        tok3 = Vocab.load_file(p)
        assert tok3.enc("café -> 4+4 你好") == tok.enc("café -> 4+4 你好")
        assert tok3.lex_min_id == tok.lex_min_id and tok3.word_min_id == tok.word_min_id


def test_unigram_model_save_load_lex_ent_swap_and_parity():
    torch.manual_seed(7)
    tok = _make_test_unigram(use_cpp=True)
    cfg = Config(
        d=64, n_head=4, kv_heads=2, head=16, mlp=128, loop_mlp=128, coda_mlp=128,
        n_pre=1, n_loop=1, coda=1, chunk=16, expand=64, dv=32,
        small_emb=True, words=len(tok), in_proj=True, dw=48, id_dim=16,
        lex_ent=64, lex_min_id=tok.lex_min_id,
        qk_norm=True, relu2=True, fed_once=True, mem_gate=True,
    )
    m = SLM(cfg)
    m.tok = tok
    assert m.lex_ent.vocab_lo == tok.lex_min_id
    # Band 0 punct/symbol is NOT a LexEnt key; Band 1 cont, Band 2 word, and digits ARE keys!
    probe_ids = torch.tensor([PAD, USER, ord("."), ord("5"), VOCAB, tok.lex_min_id, tok.word_min_id])
    got_keys = m.lex_ent._is_key(probe_ids).tolist()
    assert got_keys == [False, False, False, True, False, True, True]

    # Save & reload checkpoint
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        m2 = load(str(Path(td) / "model.pt"), "cpu")
    assert m2.tok.is_unigram and m2.tok.lex_min_id == tok.lex_min_id and m2.tok.word_min_id == tok.word_min_id
    assert torch.equal(m2.vocab, m.vocab) and torch.equal(m2.word_ids, m.word_ids)

    # Exact fp64 forward == prefill == step parity across 3 chunks (exercises LexEnt OOW read/write!)
    m64 = m2.double().eval()
    seq = [BOS, USER] + tok.enc("Marcus lives in Paris. " * 12 + "Where does Marcus live?") + [ASST]
    assert len(seq) >= 48
    x = torch.tensor([seq[:48]], dtype=torch.long)
    with torch.no_grad():
        logits_fwd, *_ = m64.forward(x)
        st = m64.init_state(1, "cpu")
        m64.prefill(x[:, :-1], st)
        last_pf = m64.step(x[:, -1], st)
        st2 = m64.init_state(1, "cpu")
        outs = [m64.step(x[:, t], st2) for t in range(x.shape[1])]
        logits_step = torch.stack(outs, dim=1)
    assert (logits_fwd[:, -1] - last_pf).abs().max().item() < 1e-11
    assert (logits_fwd - logits_step).abs().max().item() < 1e-11

    # Swap training with fixed Band 0 + Band 1 works cleanly and backprops
    m.train()
    fixed = torch.zeros(len(tok), dtype=torch.bool)
    fixed[[i - VOCAB for i in tok.fixed_ids()]] = True
    idx = torch.tensor([seq[:32], seq[:32]], dtype=torch.long)
    said = torch.zeros_like(idx, dtype=torch.bool)
    said[:, 20:] = True
    gen = torch.Generator().manual_seed(99)
    plan = draw(idx, said, None, None, None, len(tok), 8, 1.0, 1.0, gen, cfg.dw - cfg.id_dim, True, cfg.id_dim, fixed)
    # No fixed Band 0/Band 1 piece may be marked eligible!
    assert not (plan.eligible & fixed).any()
    with standing(m, plan.rows(m.vocab, m.id_scale)):
        loss, *_ = m.loss(plan.remap(idx), said.float(), torch.zeros_like(said))
        loss.backward()
    assert torch.isfinite(loss) and m.vocab.grad is not None


def test_legacy_vocab_backward_compat():
    tok = Vocab(["the", "cat", "dog", "-s", "->"])
    assert not tok.is_unigram and tok.lex_min_id == VOCAB and tok.word_min_id == VOCAB
    cfg = Config(d=64, n_head=4, kv_heads=2, head=16, mlp=128, n_pre=1, n_loop=1, coda=1,
                 chunk=16, expand=64, dv=32, small_emb=True, words=len(tok), in_proj=True,
                 dw=48, id_dim=16, lex_ent=64)
    m = SLM(cfg)
    m.tok = tok
    assert m.lex_ent.vocab_lo == VOCAB
    with tempfile.TemporaryDirectory() as td:
        save(m, td)
        m2 = load(str(Path(td) / "model.pt"), "cpu")
    assert not m2.tok.is_unigram and m2.tok.words == tok.words
    assert torch.equal(m2.vocab, m.vocab) and torch.equal(m2.word_ids, m.word_ids)


def test_wiki_stopword_load_guard():
    assert is_stopword_query("what")
    assert is_stopword_query("Who")
    assert is_stopword_query("the")
    assert is_stopword_query("a")
    assert not is_stopword_query("dict_what")
    assert not is_stopword_query("def_what")
    assert not is_stopword_query("photosynthesis")
    assert not is_stopword_query("mars")

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "mini_wiki.sqlite"
        con = sqlite3.connect(str(db))
        con.execute("CREATE TABLE articles (slug TEXT PRIMARY KEY, title TEXT, source TEXT, brief TEXT, lead TEXT, res_lead TEXT, body TEXT, body_len INT)")
        con.execute("CREATE VIRTUAL TABLE articles_fts USING fts5(title, content='articles', content_rowid='rowid')")
        con.execute("CREATE TABLE dictionary (slug TEXT PRIMARY KEY, word TEXT, brief TEXT, lead TEXT, body TEXT)")
        con.execute("INSERT INTO articles VALUES ('mars', 'Mars', 'simple', 'Mars is a planet.', 'Mars is the fourth planet.', 'Mars is the fourth planet.', 'Mars is the fourth planet from the Sun.', 39)")
        con.execute("INSERT INTO articles VALUES ('what_song', 'What (song)', 'en', 'A song.', 'A song.', 'A song.', 'What is a song.', 15)")
        con.execute("INSERT INTO articles_fts(articles_fts) VALUES ('rebuild')")
        con.execute("INSERT INTO dictionary VALUES ('what', 'what', 'what (pronoun) which thing.', 'what (pronoun) which thing.', 'what (pronoun): which thing or things.')")
        con.commit()
        con.close()

        idx = LocalWikiIndex(db)
        # Bare stopwords & pure-stopword phrases MUST NOT hijack!
        assert idx.lookup("what") is None
        assert idx.lookup("who") is None
        assert idx.lookup("who are you") is None
        assert idx.lookup("what is it") is None
        # Explicit dictionary prefix STILL resolves!
        hit_d = idx.lookup("dict_what")
        assert hit_d is not None and hit_d["slug"] == "dict_what"
        # Real articles STILL resolve!
        hit_m = idx.lookup("mars")
        assert hit_m is not None and hit_m["slug"] == "mars"

        # WikiSetStore.resolve also blocks bare stopwords without creating sets/dict_what.pt!
        store = WikiSetStore(None, SetDir(td), idx, live=False)
        assert store.resolve("what") is None
        assert not (Path(td) / "dict_what.pt").exists()


def test_tasks_conversation_under_unigram():
    """End-to-end check that slm.tasks generates training conversations cleanly under Unigram Vocab,
    including D306 t_chat_mem upgrades (unspaced math, nested spatial, >512-tok no-<load> recall)."""
    tok = _make_test_unigram(use_cpp=True)
    # Also include all short-list words so every task generator exercises real 1-token entities
    extra_b2 = set()
    for pool in (T.WORDS, T.ATTRS, T.COLORS, T.ANIMALS, T.FOODS, T.PEOPLE, T.THINGS, T.PREPS):
        for w in pool:
            if w.isascii() and w.isalpha() and w.islower():
                extra_b2.add(w.encode())
    have_b2 = {tok.pieces[i] for i in range(tok.word_min_id - VOCAB, len(tok))}
    add_b2 = sorted(extra_b2 - have_b2)
    tok = Vocab.unigram(
        tok.pieces + add_b2,
        tok.scores + [-4.5] * len(add_b2),
        tok.lex_min_id,
        tok.word_min_id,
        use_cpp=True,
    )
    rng = random.Random(2026)
    seen_chat = 0
    for i in range(24):
        conv = T.conversation(rng, 1024, 256, tok)
        assert len(conv.turns) > 0
        for turn in conv.turns:
            assert len(turn.toks) > 0 and CAP not in turn.toks
            if turn.spots:
                for _at, sp_list in turn.spots.items():
                    for a, b in sp_list:
                        assert a < 0 or (0 <= a <= b < len(turn.toks))
    # Verify exact columnar pointer chains on unspaced arithmetic (`4+4`, `15+27`, `84-29`, `7*9`) under Unigram!
    for expr, a_n, b_n, op_n, gold_s in (
        ("4+4", 4, 4, "+", "8"),
        ("15+27", 15, 27, "+", "42"),
        ("84-29", 84, 29, "-", "55"),
        ("7*9", 7, 9, "*", "63"),
    ):
        w_m = T.World(random.Random(101), tok=tok)
        w_m.training = True
        got_s = T.columns(w_m, expr, a_n, b_n, op_n)
        assert got_s == gold_s and len(w_m.trace) == len(gold_s) and len(w_m.spots) == len(gold_s)
        for sps in w_m.spots.values():
            for si, sj in sps:
                assert 0 <= si <= sj < len(tok.enc(expr))
    # Verify t_add/t_sub/t_mul emit ~25% unspaced operators when varied_body > 0
    for fn_m, op_m in ((T.t_add, "+"), (T.t_sub, "-"), (T.t_mul, "*")):
        seen_unsp = False
        for s_m in range(40):
            wm = T.World(random.Random(900 + s_m), tok=tok)
            wm.training = True
            wm.varied_body = T.VARIED_BODY
            pr_m, _ = fn_m(wm)
            if f"{op_m}" in pr_m and f" {op_m} " not in pr_m:
                assert wm.trace and wm.spots
                seen_unsp = True
                break
        assert seen_unsp, f"{fn_m.__name__} did not emit unspaced {op_m}"

    # Directly exercise t_chat_mem across 80 seeds (covers Episode D >512-tok recall, columnar unspaced math, nested spatial)
    saw_long_recall = saw_spatial = saw_unspaced = False
    for seed in range(80):
        r2 = random.Random(7000 + seed)
        w = T.World(r2, tok=tok)
        w.training = True
        w.left = 1024
        w.at = (0, 256)
        prompt, policy = T.t_chat_mem(w)
        assert isinstance(prompt, str) and prompt
        assert CAP not in tok.enc(prompt)
        if any("Back at the start" in fu[0] or "still remember" in fu[0] or "Remind me what my" in fu[0] for fu in w.long_followups):
            saw_long_recall = True
        if "Where is the " in prompt and " in the " in prompt:
            saw_spatial = True
        if any(op in prompt for op in ("+", "-", "*", "/")) and (" " not in prompt.split()[-1].strip("?")):
            env = T.Rec(w, len(tok.enc(prompt)) + 2)
            ans_m = policy(env)
            assert ans_m and THINK in env.toks and len(env._abs_chains) >= 1
            saw_unspaced = True
    assert saw_long_recall and saw_spatial and saw_unspaced, (saw_long_recall, saw_spatial, saw_unspaced)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton LexEnt parity test")
def test_unigram_cuda_triton_lex_ent_parity():
    torch.manual_seed(11)
    tok = _make_test_unigram(use_cpp=True)
    cfg = Config(
        d=64, n_head=4, kv_heads=2, head=16, mlp=128, loop_mlp=128, coda_mlp=128,
        n_pre=1, n_loop=1, coda=2, chunk=16, expand=64, dv=32,
        small_emb=True, words=len(tok), in_proj=True, dw=48, id_dim=16,
        lex_ent=64, lex_min_id=tok.lex_min_id,
        qk_norm=True, relu2=True, fed_once=True, mem_gate=True,
    )
    m = SLM(cfg).cuda().eval()
    m.tok = tok
    # Make o_ent non-zero so LexEnt reads measurably affect logits!
    with torch.no_grad():
        m.lex_ent.o_ent.weight.normal_(std=0.2)
    seq = [BOS, USER] + tok.enc("Marcus lives in Paris... -> " * 8 + "Where does Marcus live?") + [ASST]
    x = torch.tensor([seq[:48]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        logits_fwd, *_ = m.forward(x)
        st = m.init_state(1, "cuda")
        m.prefill(x[:, :-1], st)
        last_pf = m.step(x[:, -1], st)
        st2 = m.init_state(1, "cuda")
        outs = [m.step(x[:, t], st2) for t in range(x.shape[1])]
        logits_step = torch.stack(outs, dim=1)
    assert (logits_fwd[:, -1] - last_pf).abs().max().item() < 1e-3
    assert (logits_fwd - logits_step).abs().max().item() < 1e-3


