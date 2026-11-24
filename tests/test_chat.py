"""Tests for automatic JSON transcript logging in `chat.py`."""
import json
import sys
import torch

import chat
from slm.model import Config, SLM, save
from slm.tok import READ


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


def test_chat_main_logs_json_turns_automatically(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    m = SLM(Config(d=32, n_head=2, kv_heads=1, head=16, mlp=64, n_pre=1, n_loop=1, max_loops=2, chunk=8, dk=16, dv=8))
    save(m, str(ckpt_dir))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["chat.py", str(ckpt_dir / "model.pt"), "--dir", str(tmp_path / "sb"), "--sets", str(tmp_path / "sets")])

    inputs = iter(["hello", "/reset", "/quit"])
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
    assert "started" in data and "ended" in data
    assert len(data["turns"]) == 3

    t0, t1, t2 = data["turns"]
    assert t0["type"] == "turn"
    assert t0["input"] == "hello"
    assert t0["answer"] == "hi back"
    assert t0["tokens"] == 3
    assert t0["loops_per_token"] == round(4 / 3, 4)
    assert t0["pos"] == 3
    assert t0["thoughts"] == [["a", "b"]]
    assert t0["calls"] == [{"op": "<read>", "args": "note.txt", "ok": True, "result": "hello world"}]

    assert t1["type"] == "command" and t1["input"] == "/reset" and t1["output"] == "session reset"
    assert t2["type"] == "command" and t2["input"] == "/quit" and t2["output"] == "quit"
