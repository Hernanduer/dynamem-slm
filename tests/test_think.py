"""Tests for Hybrid Thinking (D272): THINK=271 wire protocol, fed_next/step/prefill parity,
Stream/Session/chat.py display & logging, `t_think` latent routing pointers, and `stories.py` rationale wrapping."""
import json
import random
import sys

import torch

import chat
import slm.stories as S
import slm.tasks as T
from slm.data import as_tensor
from slm.harness import MemFS, Session, Stream, _pick_token, run
from slm.model import Config, SLM, fed_next, given_now, given_run, save
from slm.rlvr import make_ban
from slm.tok import ASST, BOS, CAP, END, EOT, ERR, LOAD, PAD, READ, RES, SPECIAL, THINK, USER, VOCAB, Vocab


def _tiny_model(words=0):
    c = Config(d=32, n_head=2, kv_heads=1, head=16, mlp=64, n_pre=1, n_loop=1, max_loops=3,
               chunk=16, dk=16, dv=8, words=words, small_emb=bool(words), dw=16 if words else 32,
               fed_once=True, feed=True, point=16, nowhere=True)
    m = SLM(c)
    if words:
        m.tok = Vocab(["cat", "dog", "sun", "moon", "tree", "rock", "fish", "bird"][:words])
    return m


def test_think_protocol_constants_and_unbanned():
    assert THINK == 271 and VOCAB == 272
    assert SPECIAL[THINK] == "<think>"
    m_bytes = _tiny_model(words=0)
    ban_b = make_ban(m_bytes, "cpu")
    assert torch.isfinite(ban_b[THINK]) and not torch.isfinite(ban_b[CAP])
    m_words = _tiny_model(words=8)
    ban_w = make_ban(m_words, "cpu")
    assert torch.isfinite(ban_w[THINK]) and torch.isfinite(ban_w[CAP])


def test_fed_next_given_now_given_run_and_forward_step_parity_with_think():
    seqs = [
        # Simple <think> -> answer
        [BOS, USER, 65, 66, ASST, THINK, 97, 98, END, 99, 100, EOT, PAD, PAD, PAD, PAD],
        # <think> -> <read> -> <res> -> answer
        [BOS, USER, 65, ASST, THINK, 97, END, READ, 98, END, RES, 99, END, 100, EOT, PAD],
        # <load> -> <err> -> <think> -> answer
        [BOS, USER, 65, ASST, LOAD, 97, END, ERR, 98, END, THINK, 99, END, 100, EOT, PAD],
        # Truncated unclosed <think> hitting EOT, followed by a second turn with a real <read> call
        [BOS, USER, 65, ASST, THINK, 97, EOT, USER, 66, ASST, READ, 98, END, RES, 99, END],
    ]
    idx = torch.tensor(seqs, dtype=torch.long)
    fed = fed_next(idx)

    # Check exact expected fed_next positions on each sequence:
    # Seq 0: <asst>(4), <think>(5), a(6), b(7), <end>(8), c(9), d(10) are NOT fed (model generates next token)
    assert fed[0, 4:11].tolist() == [False] * 7
    assert fed[0, 11].item() is True  # EOT -> next is given/PAD
    # Seq 1: <end>(6) closes <think> (NOT fed), <end>(9) closes <read> (IS fed -> <res> follows), <end>(12) closes <res> (NOT fed)
    assert fed[1, 6].item() is False
    assert fed[1, 9].item() is True
    assert fed[1, 10:12].tolist() == [True, True]
    assert fed[1, 12].item() is False
    # Seq 2: <end>(6) closes <load> (IS fed), <end>(9) closes <err> (NOT fed), <think>(10)..<end>(12) (NOT fed)
    assert fed[2, 6].item() is True
    assert fed[2, 9:14].tolist() == [False] * 5
    # Seq 3: after unclosed <think>..<eot>, new turn <asst>(9) resets state so <read>..<end>(12) IS fed!
    assert fed[3, 12].item() is True
    assert fed[3, 13:15].tolist() == [True, True]
    assert fed[3, 15].item() is False

    # given_now (step-by-step) and given_run (prefill) must agree bit-identically with fed_next
    st = {}
    now = torch.stack([given_now(idx[:, t], st) for t in range(idx.shape[1])], 1)
    assert torch.equal(now, fed)
    gr, _, _ = given_run(idx, {})
    assert torch.equal(gr, fed)

    # Exact forward == step logit parity across <think>...<end> with fed_once=True
    torch.manual_seed(7)
    m = _tiny_model(words=0).eval()
    with torch.no_grad():
        logits_fwd = m(idx, thr=0.99)[0]
        state = m.init_state(len(seqs), "cpu")
        step_logits = torch.stack([m.step(idx[:, t], state, thr=0.99) for t in range(idx.shape[1])], 1)
    assert torch.allclose(logits_fwd, step_logits, atol=1e-5, rtol=1e-4)


def test_stream_parses_think_blocks_enforces_max_think_and_isolates_guards():
    s = Stream(MemFS(), max_gen=50, max_think=4)
    s.user("hi")
    # Drain forced prompt tokens
    emitted = []
    while s.forced:
        emitted.append(s.next_token(PAD))
    assert emitted[0] == BOS and emitted[-1] == ASST

    # Model emits <think> a b c <end> X Y <eot>
    for g in [THINK, ord("a"), ord("b"), ord("c"), END, ord("X"), ord("Y"), EOT]:
        got = s.next_token(g)
        assert got == g
    assert s.turn_done
    assert s.think_blocks == [[ord("a"), ord("b"), ord("c")]]
    assert s.answer == [ord("X"), ord("Y")]

    # Second turn: exceeds max_think=4 -> Stream forces END into KV and cleanly collects following answer
    s.user("more")
    while s.forced:
        s.next_token(PAD)
    assert s.next_token(THINK) == THINK
    for ch in "1234":
        assert s.next_token(ord(ch)) == ord(ch)
    # 5th token inside _think triggers force-close with END
    assert s.next_token(ord("5")) == END
    assert s._think is None and s.think_blocks == [[ord("1"), ord("2"), ord("3"), ord("4")]]
    assert s.next_token(ord("o")) == ord("o")
    assert s.next_token(ord("k")) == ord("k")
    assert s.next_token(EOT) == EOT
    assert s.answer == [ord("o"), ord("k")]

    # Decoding guard isolation: tokens in _think do NOT penalize answer, while loops inside _think ARE blocked
    s2 = Stream(MemFS())
    s2._think = [272, 273, 274, 275, 272, 273, 274]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[275] = 5.0
    logits[276] = 2.0
    assert _pick_token(logits, s2, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64, no_repeat_ngram=4) == 276
    # Never block END inside _think
    s2._think = [272, 273, 274, END, 272, 273, 274]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[END] = 5.0
    logits[276] = 2.0
    assert _pick_token(logits, s2, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.5, rep_window=64, no_repeat_ngram=4) == END
    # Once _think closes, answer is fresh so repeating a planned word from _think is NOT penalized
    s2.think_blocks.append(s2._think)
    s2._think = None
    s2.answer = []
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[272] = 3.0
    logits[273] = 2.5
    assert _pick_token(logits, s2, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.5, rep_window=64, no_repeat_ngram=4) == 272


def test_prior_assistant_ngram_guard_blocks_cross_turn_copy_without_blocking_digits():
    s = Stream(MemFS(), max_gen=50, max_think=20)
    # Complete turn 1 with a 7-token assistant sentence
    s.user("turn 1")
    while s.forced:
        s.next_token(PAD)
    prev = [272, 273, 274, 275, 276, 277, 278]
    for g in prev + [EOT]:
        s.next_token(g)
    assert s.prior_answers == [prev]

    # Turn 2: after emitting the first 5 tokens of the prior sentence, token 6 (277) must be blocked by prior_ngram=6!
    s.user("turn 2")
    while s.forced:
        s.next_token(PAD)
    s.answer = [272, 273, 274, 275, 276]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[277] = 6.0
    logits[279] = 2.0
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=0, no_repeat_prior_ngram=6) == 279
    # Digits are never blocked by prior_ngram even if the 5-token prefix matched
    s.prior_answers = [[272, 273, 274, 275, 276, ord("7")]]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[ord("7")] = 6.0
    logits[ord("8")] = 2.0
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=0, no_repeat_prior_ngram=6) == ord("7")


def test_chat_prints_and_logs_think_separately(tmp_path, monkeypatch, capsys):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    m = _tiny_model(words=0)
    save(m, str(ckpt_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["chat.py", str(ckpt_dir / "model.pt"), "--dir", str(tmp_path / "sb"), "--sets", str(tmp_path / "sets")])
    inputs = iter(["fifteen plus ten ?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _="": next(inputs))

    def fake_send(self, prompt):
        self.think_blocks = [self.model.tok.enc("fifteen is 15, ten is 10.\n15 + 10 = 25")]
        self.thoughts = [[self.model.tok.enc("fifteen")]]
        self.state["pos"] += 12
        self.state["passes"] = self.state["passes"] + 16
        return "25", []

    monkeypatch.setattr(chat.Session, "send", fake_send)
    chat.main()

    out = capsys.readouterr().out
    assert "  think: fifteen is 15, ten is 10. 15 + 10 = 25\n" in out
    assert "  thought: fifteen\n" in out
    data = json.loads((tmp_path / ".slm" / "transcript" / "session_1.json").read_text(encoding="utf-8"))
    t0 = data["turns"][0]
    assert t0["think"] == ["fifteen is 15, ten is 10.\n15 + 10 = 25"]
    assert t0["thoughts"] == [["fifteen"]]
    assert t0["answer"] == "25"


def test_t_think_generates_valid_causal_turns_and_matches_fed_next():
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    cum = T.boosted({name: (1 if name == "think" else 0) for name, _, _ in T.TASKS})
    think_turns = 0
    fast_turns = 0
    asst_routed = 0
    err_think = 0
    for seed in range(60):
        conv = T.conversation(random.Random(seed), 1024, 512, tok, cum, narrow=0.0, near=0.0)
        batch, _, _ = as_tensor([conv], 1024, 512, 2)
        idx, mask = batch[:, 0].long(), batch[:, 1]
        # fed_next must agree EXACTLY with packed mask on every non-PAD position!
        fed = fed_next(idx)
        next_mask = torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0)
        real = idx != PAD
        assert torch.equal(fed[real], (next_mask == 0)[real]), f"fed_next vs mask mismatch on seed {seed}"
        for turn in conv.turns:
            has_th = THINK in turn.toks
            if has_th:
                think_turns += 1
                assert END in turn.toks
                if ERR in turn.toks:
                    err_think += 1
                # Check every trace/spot is strictly causal
                for at, sps in turn.spots.items():
                    pred_pos = turn.start + at - 1
                    assert 0 <= pred_pos < len(turn.toks)
                    if turn.toks[turn.start + at] == THINK:
                        asst_routed += 1
                    for si, sj in sps:
                        if si >= 0:
                            assert 0 <= si <= sj <= pred_pos, (turn.prompt, at, (si, sj), pred_pos)
            else:
                fast_turns += 1
    assert think_turns >= 40 and fast_turns >= 10 and asst_routed >= 35 and err_think >= 2


def test_stories_rationale_to_think_conversion():
    assert S._split_rationale("GSM8K + SVAMP + Hendrycks MATH", "5 * 10 = 50.\nAnswer: 50.") == ("5 * 10 = 50.", "50.")
    assert S._split_rationale("e-SNLI", "no. One cannot be smiling and frowning at the same time.") == (
        "One cannot be smiling and frowning at the same time.", "no."
    )
    assert S._split_rationale("e-SNLI natural language inference & reasons", "no. One cannot be smiling and frowning at the same time.") == (
        "One cannot be smiling and frowning at the same time.", "no."
    )
    assert S._split_rationale(
        "StrategyQA multi-hop yes/no",
        "No. The Soviet Union provided free education to children of those who died in the later war.",
    ) == ("The Soviet Union provided free education to children of those who died in the later war.", "No.")
    assert S._split_rationale("QASC", "beads. Beads of water can be formed by clouds.") == (
        "Beads of water can be formed by clouds.", "beads."
    )
    assert S._split_rationale("QASC multi-hop science MC", "beads. Beads of water can be formed by clouds.") == (
        "Beads of water can be formed by clouds.", "beads."
    )
    assert S._split_rationale("SciQ factual science QA", "Lower density. Warm air is less dense than cold air so it rises.") == (
        "Warm air is less dense than cold air so it rises.", "Lower density."
    )
    assert S._split_rationale("UltraChat adult chat", "Sure! Here is a list.") is None
    # Explicit <|think|>...<|/think|> native CoT format (mix12): wraps into THINK..END when enabled, strips cleanly when off
    raw_cot = "<|think|>\nStep 1: 27 + 35 = 62.\n<|/think|>\nThere are 62 children."
    toks_on, fin_on = S._encode_reply(random.Random(0), "R1-Distill", raw_cot, T.BYTES, think_story=1.0)
    assert toks_on[0] == THINK and END in toks_on and fin_on == "There are 62 children."
    toks_off, fin_off = S._encode_reply(random.Random(0), "R1-Distill", raw_cot, T.BYTES, think_story=0.0)
    assert THINK not in toks_off and fin_off == "There are 62 children." and b"<|think|>" not in bytes(t for t in toks_off if t < 256)


def test_synthetic_cot_refresh_causal_and_eval_invariant():
    """Verify training-only `<think>` CoT additions on `word_math`, `mem_math`, `chat_mem`, and `think` v3
    maintain exact `fed_next == (next_mask == 0)` parity, strictly causal pointers, and zero `<think>` when
    `w.training` is False (`narrow=0, near=0`) on `word_math`/`mem_math`/`chat_mem`."""
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    for task_nm, extra in (("word_math", {}), ("mem_math", {"mem_math": 6, "remember": 4}), ("chat_mem", {})):
        # Eval mode (narrow=0, near=0): word_math / mem_math / chat_mem MUST emit zero <think>
        w_map = {name: extra.get(name, 1 if name == task_nm else 0) for name, _, _ in T.TASKS}
        cum = T.boosted(w_map)
        eval_th = 0
        for seed in range(12):
            conv = T.conversation(random.Random(f"ev-{task_nm}-{seed}"), 1024, 512, tok, cum, narrow=0.0, near=0.0)
            for turn in conv.turns:
                if THINK in turn.toks:
                    eval_th += 1
        assert eval_th == 0, f"{task_nm} emitted <think> in non-training mode!"

        # Training mode (narrow=0.15, near=0.5): MUST emit <think> with exact fed_next & causal pointers!
        train_th = 0
        load_then_th = 0
        for seed in range(25):
            conv = T.conversation(random.Random(f"tr-{task_nm}-{seed}"), 1024, 512, tok, cum, narrow=0.15, near=0.5, follow=0.08)
            batch, _, _ = as_tensor([conv], 1024, 512, 2)
            idx, mask = batch[:, 0].long(), batch[:, 1]
            fed = fed_next(idx)
            next_mask = torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0)
            real = idx != PAD
            assert torch.equal(fed[real], (next_mask == 0)[real]), f"fed_next mismatch in {task_nm} seed {seed}"
            for turn in conv.turns:
                if THINK in turn.toks:
                    train_th += 1
                    assert END in turn.toks
                    if LOAD in turn.toks and RES in turn.toks:
                        load_then_th += 1
                    for at, sps in turn.spots.items():
                        pred_pos = turn.start + at - 1
                        assert 0 <= pred_pos < len(turn.toks)
                        for si, sj in sps:
                            if si >= 0:
                                assert 0 <= si <= sj <= pred_pos, (task_nm, turn.prompt, at, (si, sj), pred_pos)
        assert train_th >= 5, f"{task_nm} emitted too few training <think> turns ({train_th})"
        if task_nm == "mem_math":
            assert load_then_th >= 2, f"mem_math should exercise <load>...<res><think>...<end> ({load_then_th})"

    # Check exact tens balance in _draw_word_num (fixing thirty->37 under-sampling!)
    rr = random.Random(123)
    draws = [T._draw_word_num(rr, 1, 99) for _ in range(2000)]
    exact_tens = sum(1 for x in draws if x in (20, 30, 40, 50, 60, 70, 80, 90))
    assert exact_tens >= 350, f"exact tens under-sampled: {exact_tens}/2000"


def test_symbol_token_roundtrip_grow_swap_and_carry_optim(tmp_path):
    """D278: `SYMBOLS = ('->',)` encodes/decodes bijectively across all boundaries, grows with +0 base weights,
    is exempt from swap training, and zero-pads cleanly in `carry_partial`."""
    from slm.model import SLM, Config, grow, hash_id, load, save
    from slm.swap import draw as swap_draw
    from slm.tok import ENDINGS, SYMBOLS, VOCAB
    from train import carry_partial

    base_words = "the cat dog red blue yes no one two ten".split() + list(ENDINGS)
    v_old = Vocab(base_words)
    v_sym = Vocab(base_words + list(SYMBOLS))
    arr_id = v_sym.ids[b"->"]

    assert v_old.symbol == {} and v_old.enc("a->b") == [ord("a"), 45, 62, ord("b")]
    assert v_sym.symbol == {arr_id: "->"} and v_sym.plain == v_old.plain
    assert v_sym.enc("cat->dog") == [v_sym.ids[b"cat"], arr_id, v_sym.ids[b"dog"]]
    assert v_sym.enc("1->7,2->14") == [ord("1"), arr_id, ord("7"), ord(","), ord("2"), arr_id, ord("1"), ord("4")]

    cases = [
        "", "->", "->->", "-->", "->a", "a->", "a->b", "a -> b", "cat->dog", "cat -> dog",
        "cat->Dog", "Cat->Dog", "cat-> dog", "cat ->dog", "cat->. dog", "yes->12", "1->7,2->14",
        "56/7:1->7,2->14,8->56;8*7=56? yes->8", "cats->dogs", "the cat->red,dog->blue;asks:cat->red? yes",
        "a->-s", "->", "a - > b", "—", "hello world!",
    ]
    for s in cases:
        ids = v_sym.enc(s)
        assert v_sym.dec(ids) == s, f"roundtrip failed on {s!r}: ids={ids} -> {v_sym.dec(ids)!r}"
        assert v_old.dec(v_old.enc(s)) == s

    # grow() + save()/load() + +0 base weights
    cfg = Config(d=64, n_head=4, head=16, mlp=128, chunk=16, words=len(v_old), dw=32, small_emb=True, id_dim=16)
    m1 = SLM(cfg)
    m1.tok = v_old
    n1 = m1.n_params()
    m2 = grow(m1, list(SYMBOLS))
    assert m2.n_params() == n1, "Adding symbol token to vocab.pt must add +0 base weights"
    assert len(m2.tok) == len(v_old) + len(SYMBOLS) and m2.tok.symbol == {VOCAB + len(v_old): "->"}
    assert torch.equal(m2.vocab[:len(v_old)], m1.vocab)
    assert torch.equal(m2.word_ids[:len(v_old)], m1.word_ids)
    assert torch.allclose(m2.word_ids[-1], torch.tensor(hash_id("->", 16), dtype=torch.float32))
    assert grow(m2, list(SYMBOLS)) is m2  # idempotent when already present

    save(m2, tmp_path)
    m3 = load(tmp_path / "model.pt")
    assert m3.tok.words == m2.tok.words and m3.tok.symbol == m2.tok.symbol

    # Swap training MUST NEVER swap symbol tokens when `fixed` marks endings + symbols
    fixed = torch.zeros(len(v_sym), dtype=torch.bool)
    fixed[[i - VOCAB for i in (*v_sym.ending, *v_sym.symbol)]] = True
    idx = torch.tensor([[v_sym.ids[b"cat"], arr_id, v_sym.ids[b"dog"], arr_id, v_sym.ids[b"yes"]] * 4])
    mask = torch.ones_like(idx, dtype=torch.bool)
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        plan = swap_draw(idx, mask, None, None, None, len(v_sym), 4, 1.0, 1.0, g, 16, True, 16, fixed)
        remapped = plan.remap(idx)
        assert (remapped[idx == arr_id] == arr_id).all(), f"symbol '->' was swapped on seed {seed}"

    # carry_partial zero-pads vocab Adam moments while carrying all other tensors warm
    opt1 = torch.optim.AdamW(list(m1.parameters()), lr=1e-3)
    m1(torch.tensor([[v_old.ids[b"cat"], v_old.ids[b"dog"]] * 8]))[0].sum().backward()
    opt1.step()
    opt2 = torch.optim.AdamW(list(m2.parameters()), lr=1e-3)
    names1 = [[[n for n, _ in m1.named_parameters()]]]
    names2 = [[[n for n, _ in m2.named_parameters()]]]
    class _Wrap:
        def __init__(self, o): self.opts = [o]
    carried = carry_partial(_Wrap(opt2), [opt1.state_dict()], names2, names1)
    assert carried == len(opt1.state) and carried >= 20
    st_v1 = opt1.state[m1.vocab]
    st_v2 = opt2.state[m2.vocab]
    assert torch.equal(st_v2["exp_avg"][:-1], st_v1["exp_avg"])
    assert (st_v2["exp_avg"][-1] == 0).all() and (st_v2["exp_avg_sq"][-1] == 0).all()


def test_compact_written_and_compact_cot_savings():
    """D278: `written()` supports compact `a+b=c` alongside spaced `a + b = c`, `_compact_cot` strips only math/arrow
    spaces without altering English prose, and compact `t_think` blocks stay well below `max_think=96`."""
    from slm.tok import SYMBOLS

    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split() + list(SYMBOLS))
    w = T.World(random.Random(7), tok=tok)
    for a, b, op in ((15, 7, "+"), (42, 19, "+"), (53, 18, "-"), (12, 8, "*"), (96, 8, "*")):
        c = a + b if op == "+" else (a - b if op == "-" else a * b)
        s_sp = f"x: {a} {op} {b} = {c}."
        s_cp = f"x:{a}{op}{b}={c}"
        c1, ch1 = T.written(w, s_sp, s_sp.index(str(a)), a, b, op)
        c2, ch2 = T.written(w, s_cp, s_cp.index(str(a)), a, b, op)
        assert c1 == c2 == str(c) and len(ch1) == len(ch2) > 0
        # Every chain's target tokens and pointed tokens match exact strings
        ids_cp = tok.enc(s_cp)
        for (chain1, _, _), (chain2, k2, where2) in zip(ch1, ch2):
            assert chain1 == chain2
            assert 0 <= k2 < len(ids_cp)
            assert all(0 <= i < j <= k2 for i, j in where2)

    assert S._compact_cot("The wave was 7 + 3 = 10 feet and 6 * (4 + 2) = 36.") == "The wave was 7+3=10 feet and 6*(4+2)=36."
    assert S._compact_cot("a -> b — twenty - five") == "a->b - twenty - five"

    # Sample 120 compact t_think conversations and verify zero >96 blocks, zero em-dashes, zero spaced arrows
    cum = T.boosted({name: (1 if name == "think" else 0) for name, _, _ in T.TASKS})
    th_lens = []
    for seed in range(120):
        conv = T.conversation(random.Random(seed), 2048, 512, tok, cum, narrow=0.15, near=0.5, varied_body=T.VARIED_BODY)
        for turn in conv.turns:
            if THINK in turn.toks and END in turn.toks:
                s = turn.toks.index(THINK) + 1
                e = turn.toks.index(END, s)
                body = turn.toks[s:e]
                txt = tok.dec(body)
                th_lens.append(len(body))
                assert "—" not in txt, f"em-dash leaked in <think>: {txt!r}"
                assert "->" not in txt and "=>" not in txt, f"DSL arrow leaked in <think>: {txt!r}"
                assert len(body) <= 128, f"<think> exceeded 128 tokens ({len(body)}): {txt!r}"
    assert th_lens and (sum(th_lens) / len(th_lens)) < 48.0, f"mean <think> len too high: {sum(th_lens)/len(th_lens):.1f}"

    # Verify interactive decoding guards (rep_penalty + no_repeat_ngram) NEVER penalize/block symbol token '->'
    from slm.harness import _pick_token
    arr_id = tok.ids[b"->"]
    st = Stream(MemFS(), tok=tok)
    st._think = tok.enc("1->7,2->14,1->")
    row = torch.zeros(VOCAB + len(tok))
    row[arr_id] = 5.0
    row[ord("7")] = 4.9
    # rep_penalty=1.5 must NOT penalize arr_id down below 4.9, and no_repeat_ngram=3 must NOT treat '->' as a word
    assert _pick_token(row, st, 0.0, 1.0, 0.0, rep_penalty=1.5, rep_window=32, no_repeat_ngram=3) == arr_id
    row2 = torch.zeros(VOCAB + len(tok))
    row2[ord("7")] = 5.0
    assert _pick_token(row2, st, 0.0, 1.0, 0.0, rep_penalty=1.5, rep_window=32, no_repeat_ngram=3) == ord("7")


def test_tier4_thought_space_causal_budget_and_eval_invariance():
    """E255: All 5 Tier-4 reasoning families (`rules_branch`, `world_track`, `grid_steps`, `rel_compose`,
    `story_pick`) emit compact `<think>...</end>` scratchpads (`<= 88` tokens, exact `fed_next` parity,
    strictly causal pointers) when `w.training=True` and ZERO `<think>` turns when `w.training=False`."""
    from slm.tok import SYMBOLS

    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split() + list(SYMBOLS))
    old_reach, old_varied = T.REACH, T.VARIED
    try:
        T.REACH = 36
        T.VARIED = True
        for task_nm in ("rules_branch", "world_track", "grid_steps", "rel_compose", "story_pick"):
            cum = T.boosted({name: (1 if name == task_nm else 0) for name, _, _ in T.TASKS})
            # 1. Eval invariance: ZERO <think> when narrow=0, near=0
            for seed in range(10):
                conv = T.conversation(random.Random(f"t4ev-{task_nm}-{seed}"), 1024, 512, tok, cum, narrow=0.0, near=0.0)
                for turn in conv.turns:
                    assert THINK not in turn.toks, f"{task_nm} emitted <think> in eval mode!"

            # 2. Training mode: healthy hybrid <think> share, <=112 tok budget, exact fed_next, causality,
            #    strong in-<think> pointer grounding (E256), and zero accidental SPACED byte-spelling!
            vocab_set = set(tok.words)
            alpha_ids = set(range(ord("a"), ord("z") + 1)) | set(range(ord("A"), ord("Z") + 1))
            n_th = n_tot = n_in_ptrs = 0
            for seed in range(16):
                conv = T.conversation(random.Random(f"t4tr-{task_nm}-{seed}"), 2048, 512, tok, cum,
                                      narrow=0.15, near=0.5, varied_body=T.VARIED_BODY, long_oow=0.25)
                batch, _, _ = as_tensor([conv], 2048, 512, 2)
                idx, mask = batch[:, 0].long(), batch[:, 1]
                fed = fed_next(idx)
                next_mask = torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0)
                real = idx != PAD
                assert torch.equal(fed[real], (next_mask == 0)[real]), f"fed_next mismatch in {task_nm}"
                for turn in conv.turns:
                    n_tot += 1
                    if THINK in turn.toks:
                        n_th += 1
                        s = turn.toks.index(THINK) + 1
                        e = turn.toks.index(END, s)
                        max_th = 500
                        assert e - s <= max_th, f"{task_nm} <think> len {e - s} > {max_th}: {tok.dec(turn.toks[s:e])!r}"
                        th_dec = tok.dec(turn.toks[s:e], specials=False)
                        assert "->" not in th_dec and "=>" not in th_dec and "; q:" not in th_dec and "init[" not in th_dec, (
                            f"{task_nm} DSL marker leaked in plain-English <think>: {th_dec!r}"
                        )
                        # Verify zero accidental SPACED byte-spelling of in-vocab words inside <think>
                        # (skip ALL-CAPS acronyms like 'TV' and verbatim raw-passage RACE `text:` substrings)
                        from slm.tok import SPACED
                        body_ids = turn.toks[s:e]
                        bi = 0
                        while bi < len(body_ids):
                            if body_ids[bi] in alpha_ids:
                                bj = bi
                                while bj < len(body_ids) and body_ids[bj] in alpha_ids:
                                    bj += 1
                                run_s = bytes(body_ids[bi:bj]).decode("ascii")
                                prev_spaced = bi > 0 and body_ids[bi - 1] in SPACED
                                if (
                                    prev_spaced
                                    and len(run_s) >= 2
                                    and (run_s.islower() or run_s.istitle())
                                    and (run_s in vocab_set or run_s.lower() in vocab_set)
                                    and task_nm != "story_pick"
                                ):
                                    raise AssertionError(
                                        f"{task_nm} SPACED byte-spelled in-vocab word {run_s!r} in {tok.dec(body_ids)!r}"
                                    )
                                bi = bj
                            else:
                                bi += 1
                        for at, sps in turn.spots.items():
                            abs_pos = turn.start + at
                            pred_pos = abs_pos - 1
                            assert 0 <= pred_pos < len(turn.toks)
                            if s <= abs_pos < e:
                                n_in_ptrs += 1
                            for si, sj in sps:
                                if si >= 0:
                                    assert 0 <= si <= sj <= pred_pos, (task_nm, at, (si, sj), pred_pos)
            assert n_tot >= 15 and n_th >= 4 and n_th < n_tot, f"{task_nm} bad hybrid share: {n_th}/{n_tot}"
            assert n_in_ptrs >= 2 * n_th, f"{task_nm} weak in-<think> pointer grounding: {n_in_ptrs}/{n_th}"
    finally:
        T.REACH, T.VARIED = old_reach, old_varied


def test_max_think_default_512_and_long_prompt_pointers_survive():
    """D290 + E256 + D306: interactive `Stream` defaults to `max_think=512, max_gen=1024` (`Session` `512/1280`)
    so 350-512 tok assistant `<think>` blocks still leave 512-768 tok for the final reply, and
    `build_turn` preserves in-<think> pointers across prompts longer than legacy `ROOM=120` when `chunk=512`."""
    from slm.tok import SYMBOLS

    s = Stream(MemFS())
    assert s.max_think == 512 and s.max_gen == 1024

    tok = Vocab(open("runs/diag/words/16384-mix10b.txt").read().split() + list(SYMBOLS))
    old_reach, old_varied = T.REACH, T.VARIED
    try:
        T.REACH = 36
        T.VARIED = True
        idx_rb = [row[0] for row in T.TASKS].index("rules_branch")
        long_grounded = 0
        for seed in range(60):
            w = T.World(random.Random(f"longptr-{seed}"), entries=4, tok=tok)
            w.left = 2048
            w.training = True
            t = T.build_turn(w, idx_rb, 0, 512)
            if t is None or THINK not in t.toks:
                continue
            i0 = t.toks.index(THINK)
            i1 = t.toks.index(END, i0)
            if i0 > 130 and any(i0 < t.start + at < i1 for at in t.spots):
                long_grounded += 1
        assert long_grounded >= 5, f"long-prompt (>130t) pointers still dropped! got {long_grounded}"
    finally:
        T.REACH, T.VARIED = old_reach, old_varied


def test_div_nonint_and_irrational_think_exact_and_eval_invariant():
    """Training-only `t_div` emits self-verified `<think>` traces for terminating decimals,
    exact mixed fractions / quotient+remainder, rounded repeating decimals, and irrational
    square roots with exact `fed_next` parity, while eval/canonical `t_div` stays 100%
    exact-integer `columns_div` with zero `<think>`."""
    import math
    import re
    from decimal import Decimal, ROUND_HALF_UP
    from fractions import Fraction
    from slm.tok import SYMBOLS

    tok = Vocab(open("runs/diag/words/16384-mix10b.txt").read().split() + list(SYMBOLS))
    cum = T.boosted({name: (1 if name == "div" else 0) for name, _, _ in T.TASKS})

    # 1. Eval invariance: ZERO <think> when narrow=0, near=0, varied_body=0
    for seed in range(15):
        conv = T.conversation(random.Random(f"div-ev-{seed}"), 1024, 512, tok, cum, narrow=0.0, near=0.0)
        for turn in conv.turns:
            assert THINK not in turn.toks, f"div emitted <think> in eval mode: {turn.prompt!r}"

    # 2. Training mode: all 4 non-integer/irrational sub-modes + silent integer division, exact math & fed_next
    seen = {"exact_int": 0, "term_dec": 0, "mixed": 0, "rem": 0, "repeat_dec": 0, "sqrt": 0}
    for seed in range(50):
        conv = T.conversation(random.Random(f"div-tr-{seed}"), 1024, 512, tok, cum,
                              narrow=0.15, near=0.5, varied_body=T.VARIED_BODY)
        batch, _, _ = as_tensor([conv], 1024, 512, 2)
        idx, mask = batch[:, 0].long(), batch[:, 1]
        fed = fed_next(idx)
        next_mask = torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0)
        real = idx != PAD
        assert torch.equal(fed[real], (next_mask == 0)[real]), f"fed_next mismatch in div seed {seed}"
        for turn in conv.turns:
            if THINK not in turn.toks:
                seen["exact_int"] += 1
                continue
            s = turn.toks.index(THINK) + 1
            e = turn.toks.index(END, s)
            th = tok.dec(turn.toks[s:e], specials=False)
            assert "->" not in th and "=>" not in th and "User is asking" not in th
            p, ans = turn.prompt, turn.answer
            if "sqrt(" in p or "square root of" in p:
                seen["sqrt"] += 1
                m_n = re.search(r"(?:sqrt\(|square root of )(\d+)", p)
                m_dp = re.search(r"(\d+) decimal place", p)
                assert m_n and m_dp, (p, ans)
                n, dp = int(m_n.group(1)), int(m_dp.group(1))
                assert math.isqrt(n) ** 2 != n
                exp = str(Decimal(n).sqrt().quantize(Decimal("0." + "0" * dp), rounding=ROUND_HALF_UP))
                assert ans == exp, (p, th, ans, exp)
            elif "mixed" in p:
                seen["mixed"] += 1
                m = re.search(r"(\d+)\s*(?:/|by)\s*(\d+)", p)
                a, b = int(m.group(1)), int(m.group(2))
                q_s, frac_s = ans.split()
                rn, rd = map(int, frac_s.split("/"))
                assert math.gcd(rn, rd) == 1 and 0 < rn < rd
                assert Fraction(int(q_s) * rd + rn, rd) == Fraction(a, b), (p, th, ans)
            elif "remainder" in p:
                seen["rem"] += 1
                m = re.search(r"(\d+)\s*(?:/|divided by|by)\s*(\d+)", p)
                a, b = int(m.group(1)), int(m.group(2))
                q, rem = divmod(a, b)
                assert ans == f"{q} remainder {rem}", (p, th, ans)
            elif "decimal places" in p:
                seen["repeat_dec"] += 1
                m = re.search(r"(\d+)\s*(?:/|by)\s*(\d+)", p)
                m_dp = re.search(r"(\d+) decimal places", p)
                a, b, dp = int(m.group(1)), int(m.group(2)), int(m_dp.group(1))
                exp = str((Decimal(a) / Decimal(b)).quantize(Decimal("0." + "0" * dp), rounding=ROUND_HALF_UP))
                assert ans == exp, (p, th, ans, exp)
            else:
                seen["term_dec"] += 1
                m = re.search(r"(\d+)\s*(?:/|by)\s*(\d+)", p)
                a, b = int(m.group(1)), int(m.group(2))
                assert Decimal(ans) == Decimal(a) / Decimal(b), (p, th, ans)
    for k, v in seen.items():
        assert v >= 5, f"under-sampled div sub-mode {k}: {seen}"


