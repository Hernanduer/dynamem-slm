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
    assert S._split_rationale("QASC", "beads. Beads of water can be formed by clouds.") == (
        "Beads of water can be formed by clouds.", "beads."
    )
    assert S._split_rationale("SciQ factual science QA", "Lower density. Warm air is less dense than cold air so it rises.") == (
        "Warm air is less dense than cold air so it rises.", "Lower density."
    )
    assert S._split_rationale("UltraChat adult chat", "Sure! Here is a list.") is None
