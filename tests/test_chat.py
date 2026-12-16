"""Tests for automatic JSON transcript logging and interactive decoding guards in `chat.py` / `slm/harness.py`."""
import json
import sys
import torch

import chat
from slm.harness import MemFS, Stream, _pick_token
from slm.model import Config, SLM, save
from slm.tok import CAP, EOT, READ, VOCAB


def test_open_transcript_increments_sessions(tmp_path):
    p1 = chat.open_transcript(tmp_path)
    p2 = chat.open_transcript(tmp_path)
    assert p1 == tmp_path / ".slm" / "transcript" / "session_1.json"
    assert p2 == tmp_path / ".slm" / "transcript" / "session_2.json"
    # Ignores non-matching files and continues from max existing index
    (tmp_path / ".slm" / "transcript" / "notes.json").write_text("{}")
    (tmp_path / ".slm" / "transcript" / "session_10.json").write_text("{}")
    p3 = chat.open_transcript(tmp_path)
    assert p3.name == "session_11.json"


def test_decoding_guards_block_word_loops_without_touching_digits_or_calls():
    s = Stream(MemFS())
    logits = torch.full((VOCAB + 16,), -10.0)
    # Word phrase loop: [272, 273, 274, 275, 272, 273, 274] -> next 275 must be blocked by 4-gram guard
    s.answer = [272, 273, 274, 275, 272, 273, 274]
    logits[275] = 5.0
    logits[276] = 2.0
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64, no_repeat_ngram=4) == 276
    # Short letter+punctuation loop (" D: D:"): only 1 word token in 3-tok prefix must STILL be blocked by 4-gram guard!
    s.answer = [ord(" "), CAP, ord("d"), ord(":"), ord(" "), CAP, ord("d")]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[ord(":")] = 5.0
    logits[ord(".")] = 2.0
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64, no_repeat_ngram=4) == ord(".")
    # Digits like "2222" are NEVER blocked by ngram guard or penalized by rep_penalty
    s.answer = [ord("2"), ord("2"), ord("2")]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[ord("2")] = 3.0
    logits[ord("3")] = 2.9
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.5, rep_window=64, no_repeat_ngram=4) == ord("2")
    # Repetition penalty lowers repeated word token logit below fresh candidate
    s.answer = [272]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[272] = 3.0
    logits[273] = 2.5
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.5, rep_window=64, no_repeat_ngram=0) == 273
    # Inside an active tool call, guards are disabled so paths/args stay untouched
    s._call = [READ]
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.5, rep_window=64, no_repeat_ngram=4) == 272
    # Never ban EOT via ngram or rep_penalty
    s._call = None
    s.answer = [272, 273, 274, EOT, 272, 273, 274]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[EOT] = 5.0
    logits[276] = 2.0
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.5, rep_window=64, no_repeat_ngram=4) == EOT


def test_top_p_and_min_p_sampling_support():
    s = Stream(MemFS())
    logits = torch.full((VOCAB + 8,), -20.0)
    logits[272] = 4.0
    logits[273] = 3.5
    logits[274] = 0.0
    torch.manual_seed(0)
    picks = {_pick_token(logits, s, temp=1.0, top_p=0.9, min_p=0.1, rep_penalty=1.0, rep_window=64, no_repeat_ngram=0)
             for _ in range(40)}
    assert picks <= {272, 273}


def test_chat_main_logs_json_turns_automatically(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    m = SLM(Config(d=32, n_head=2, kv_heads=1, head=16, mlp=64, n_pre=1, n_loop=1, max_loops=2, chunk=8, dk=16, dv=8))
    save(m, str(ckpt_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["chat.py", str(ckpt_dir / "model.pt"), "--dir", str(tmp_path / "sb"), "--sets", str(tmp_path / "sets")])

    inputs = iter(["hello", "/rep 1.2", "/ngram 0", "/reset", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _="": next(inputs))

    def fake_send(self, prompt):
        self.thoughts = [[self.model.tok.enc("a"), self.model.tok.enc("b")]]
        self.state["pos"] += 3
        self.state["passes"] = self.state["passes"] + 4
        return "hi back", [(READ, self.model.tok.enc("note.txt"), True, "hello world")]

    monkeypatch.setattr(chat.Session, "send", fake_send)

    chat.main()

    log = tmp_path / ".slm" / "transcript" / "session_1.json"
    assert log.is_file()
    data = json.loads(log.read_text(encoding="utf-8"))
    assert data["ckpt"] == str(ckpt_dir / "model.pt")
    assert data["params"] == m.n_params()
    assert data["device"] == "cpu"
    assert data["rep_penalty"] == 1.12
    assert data["no_repeat_ngram"] == 4
    assert "started" in data and "ended" in data
    assert len(data["turns"]) == 5

    t0, t1, t2, t3, t4 = data["turns"]
    assert t0["type"] == "turn"
    assert t0["input"] == "hello"
    assert t0["answer"] == "hi back"
    assert t0["tokens"] == 3
    assert t0["loops_per_token"] == round(4 / 3, 4)
    assert t0["pos"] == 3
    assert t0["thoughts"] == [["a", "b"]]
    assert t0["calls"] == [{"op": "<read>", "args": "note.txt", "ok": True, "result": "hello world"}]

    assert t1["type"] == "command" and t1["input"] == "/rep 1.2" and t1["output"] == "rep_penalty=1.2"
    assert t2["type"] == "command" and t2["input"] == "/ngram 0" and t2["output"] == "no_repeat_ngram=0"
    assert t3["type"] == "command" and t3["input"] == "/reset" and t3["output"] == "session reset"
    assert t4["type"] == "command" and t4["input"] == "/quit" and t4["output"] == "quit"


def test_pick_token_prior_ngram_cache_and_degenerate_fallback():
    """Cached cross-turn n-gram index + single-sync greedy ban path match naive sequential guards identically."""
    s = Stream(MemFS())
    # Record a prior answer via next_token(EOT)
    s.user("q1")
    for _ in range(len(s.forced)):
        s.next_token(0)
    prior_seq = [272, 273, 274, 275, 276, 277, 278, 279]
    for tok_id in prior_seq:
        s.next_token(tok_id)
    s.next_token(EOT)
    assert s.prior_answers == [prior_seq]

    # Turn 2: matching 5-gram prefix [272..276] must block 277 via cached prior-ngram guard
    s.user("q2")
    for _ in range(len(s.forced)):
        s.next_token(0)
    s.answer = [272, 273, 274, 275, 276]
    logits = torch.full((VOCAB + 16,), -10.0)
    logits[277] = 6.0
    logits[280] = 3.0
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=4, no_repeat_prior_ngram=6) == 280
    cache_obj = s._prior_ng_cache
    assert cache_obj is not None
    # Repeated call reuses exact cached dict without rebuilding
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=4, no_repeat_prior_ngram=6) == 280
    assert s._prior_ng_cache is cache_obj

    # Direct reassignment of prior_answers invalidates cache cleanly
    s.prior_answers = [[272, 273, 274, 275, 276, 280]]
    assert _pick_token(logits, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=4, no_repeat_prior_ngram=6) == 277
    assert s._prior_ng_cache is not cache_obj

    # Degenerate all--inf fallback: banned={275} leaves only pbanned={280} finite -> banned applies, pbanned skipped!
    s.answer = [272, 273, 274, 275, 272, 273, 274]
    s.prior_answers = [[274, 275, 272, 273, 274, 280]]
    deg = torch.full((VOCAB + 16,), float("-inf"))
    deg[275] = 5.0
    deg[280] = 2.0
    assert _pick_token(deg, s, temp=0.0, top_p=1.0, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=4, no_repeat_prior_ngram=6) == 280
    # Same degenerate fallback under temp > 0
    torch.manual_seed(0)
    assert _pick_token(deg, s, temp=0.8, top_p=0.9, min_p=0.0, rep_penalty=1.0, rep_window=64,
                       no_repeat_ngram=4, no_repeat_prior_ngram=6) == 280
    # Caller's tensor must never be mutated in place
    assert deg[275].item() == 5.0 and deg[280].item() == 2.0


def test_chat_defaults_to_native_bf16_on_cuda_with_fp32_opt_out(tmp_path, monkeypatch):
    """chat.py runs native model.bfloat16() by default on bf16-capable CUDA, with --fp32 opt-out and --bf16 compat."""
    import pytest
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA bf16 required")
    from slm.harness import ingest
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    m = SLM(Config(d=64, n_head=2, kv_heads=1, head=32, mlp=128, n_pre=1, n_loop=1, max_loops=2, chunk=8,
                   dk=32, dv=16, expand=64, active=4, words=32, small_emb=True, retro_bind=16, retro_heads=2, lex_ent=32))
    save(m, str(ckpt_dir))

    seen = []
    orig_send = chat.Session.send

    def run_case(extra_args):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", [
            "chat.py", str(ckpt_dir / "model.pt"),
            "--dir", str(tmp_path / "sb"), "--sets", str(tmp_path / "sets"),
            "--wiki-db", "", "--max-gen", "4", *extra_args,
        ])
        inputs = iter(["hello", "/quit"])
        monkeypatch.setattr("builtins.input", lambda _="": next(inputs))

        def wrapped_send(self, prompt):
            seen.append((next(self.model.parameters()).dtype, self.state["dM"].dtype, ingest(self.model, "The fox is red.").dtype))
            return orig_send(self, prompt)

        monkeypatch.setattr(chat.Session, "send", wrapped_send)
        chat.main()

    run_case([])
    run_case(["--fp32"])
    run_case(["--bf16"])

    assert seen == [
        (torch.bfloat16, torch.float32, torch.float32),
        (torch.float32, torch.float32, torch.float32),
        (torch.bfloat16, torch.float32, torch.float32),
    ]
    tr_dir = tmp_path / ".slm" / "transcript"
    s1 = json.loads((tr_dir / "session_1.json").read_text(encoding="utf-8"))
    s2 = json.loads((tr_dir / "session_2.json").read_text(encoding="utf-8"))
    s3 = json.loads((tr_dir / "session_3.json").read_text(encoding="utf-8"))
    assert s1["bf16"] is True and s2["bf16"] is False and s3["bf16"] is True

