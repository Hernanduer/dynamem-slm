"""End-to-end unit & HTTP integration tests for SLM Data & CoT Studio (`tools/data_studio/`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from data_studio.catalog import DataStudio, parse_record_turns, strip_boilerplate
from data_studio.server import create_server


def test_parse_record_turns_and_strip_boilerplate():
    rec = (
        "Hi\n<|reply|>\nHello!\n"
        "<|user|>\nWhat is 5 + 7?\n<|reply|>\n"
        "<|think|>\nOkay, the user is asking about simple math. Let me start by recalling arithmetic. "
        "Add 5 and 7 to get 12. Avoid any markdown.\n<|/think|>\n12"
    )
    turns = parse_record_turns(rec, how="qa")
    assert len(turns) == 2
    assert turns[0]["prompt"] == "Hi" and turns[0]["think"] == "" and turns[0]["answer"] == "Hello!"
    assert turns[1]["prompt"] == "What is 5 + 7?"
    assert "Okay, the user is asking" in turns[1]["think"]
    assert turns[1]["answer"] == "12"

    cleaned = strip_boilerplate(turns[1]["think"])
    assert "Add 5 and 7 to get 12." in cleaned
    assert "Okay, the user" not in cleaned
    assert "Avoid any markdown" not in cleaned


def test_studio_synthetics_linter_and_http_e2e(tmp_path):
    store = tmp_path / "cot_studio"
    httpd, studio = create_server(host="127.0.0.1", port=0, store_dir=store)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    def _req(path: str, method: str = "GET", body: dict | None = None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.read()

    try:
        # 1. Static HTML/JS/CSS served cleanly
        st, html = _req("/")
        assert st == 200 and b"SLM Data &amp; CoT Studio" in html
        st, js = _req("/app.js")
        assert st == 200 and b"/api/synthetics" in js

        # 2. Overview & synthetics catalog (59 tasks)
        st, raw = _req("/api/overview")
        ov = json.loads(raw)
        assert st == 200 and ov["n_synthetics"] >= 55

        st, raw = _req("/api/synthetics")
        syn = json.loads(raw)
        names = {t["name"] for t in syn["tasks"]}
        assert {"igsm", "clrs_algo", "grid_steps", "rel_compose", "rules_branch", "world_track", "recall", "read", "think"} <= names

        # 3. Live synthetic sampling (including dependent recall/read tasks + held split)
        for tname, split in (("igsm", "train"), ("grid_steps", "held"), ("recall", "train"), ("read", "train")):
            st, raw = _req(f"/api/synthetics/sample?task={tname}&n=2&seed=17&split={split}")
            d = json.loads(raw)
            assert st == 200 and len(d["samples"]) == 2
            assert any("prompt" in s and s["prompt"] for s in d["samples"])

        # 4. Live CoT linter catches boilerplate, loops, and fast-path mismatches
        st, raw = _req("/api/lint", "POST", {
            "prompt": "If I give a blue coat to Bobby and he gives it to Anna, who has the coat?",
            "think": "Okay, the user wants a coat. Let me start by recalling history. 1+1+1+1+1+1.",
            "answer": "Anna",
            "want_think": "always",
        })
        lint_bad = json.loads(raw)
        assert lint_bad["status"] == "error"
        codes = {i["code"] for i in lint_bad["issues"]}
        assert "boilerplate:meta_preamble" in codes and "repeat_loop" in codes

        st, raw = _req("/api/lint", "POST", {
            "prompt": "If I give a blue coat to Bobby and he gives it to Anna, who has the coat?",
            "think": "Track the blue coat: given to Bobby, then Bobby gives it to Anna. So Anna has the coat.",
            "answer": "Anna.",
            "want_think": "always",
        })
        lint_ok = json.loads(raw)
        assert lint_ok["status"] == "clean" and lint_ok["think_toks"] > 0

        # 5. Path traversal guard on /api/real/items
        with pytest.raises(urllib.error.HTTPError) as exc:
            _req("/api/real/items?file=../../etc/passwd")
        assert exc.value.code == 400

        # 6. Real mix & boilerplate audit (when repo data/ is present)
        if (studio.data_root / "mix" / "mix18b-anneal.json").exists():
            st, raw = _req("/api/mixes/mix18b-anneal.json?audit=0")
            mx = json.loads(raw)
            assert st == 200 and len(mx["parts"]) >= 50
            if (studio.data_root / "mix18/train/smoltalk2_think-train.txt").exists():
                st, raw = _req("/api/real/audit?file=mix18/train/smoltalk2_think-train.txt&how=qa&sample_n=15")
                au = json.loads(raw)
                assert st == 200 and au["cot_rate"] > 0 and au["boilerplate_rate_in_cot"] > 0
                st, raw = _req("/api/real/items?file=mix18/train/smoltalk2_think-train.txt&how=qa&limit=3&filter=boilerplate")
                its = json.loads(raw)
                assert st == 200 and len(its["items"]) >= 1

        # 7. Family policy + CoT exemplar CRUD + post-process export
        st, raw = _req("/api/families", "POST", {
            "family_id": "real:smoltalk2_think-train.txt",
            "label": "SmolTalk2 Think",
            "source_type": "real",
            "cot_policy": "never",
            "postprocess_mode": "strip_external",
            "pattern_template": "Strip distilled preamble; keep direct answer only.",
        })
        assert st == 200 and json.loads(raw)["family"]["postprocess_mode"] == "strip_external"

        st, raw = _req("/api/annotations", "POST", {
            "family_id": "synth:world_track",
            "source_type": "chat_transcript",
            "source_ref": {"transcript_id": "main:session_6.json", "turn_idx": 3},
            "prompt": "I put a blue bug in a red box and a green bug in a yellow box, then swap lids. What color bug is in the red box?",
            "original_think": "The memory set blue is inside the red box.",
            "original_answer": "The bug is in the red box.",
            "unified_think": "Track contents: red box holds blue bug, yellow box holds green bug. Swapping lids does not move the bugs inside. So the red box still has the blue bug.",
            "unified_answer": "Blue.",
            "want_think": "always",
            "template_slots": "{color1} {item1} in {box1}, {color2} {item2} in {box2}; swap lids -> interior unchanged",
            "tags": ["unified-v1", "lid-swap"],
            "notes": "Fixes session_6 turn 4 memory-set confusion.",
        })
        assert st == 201
        ann_id = json.loads(raw)["annotation"]["id"]

        st, raw = _req("/api/export", "POST", {})
        exp = json.loads(raw)["export"]
        assert st == 200 and exp["n_sft_records"] == 1 and exp["n_mix_overrides"] == 1
        sft_txt = Path(exp["paths"]["sft_txt"]).read_text(encoding="utf-8")
        assert "<|think|>" in sft_txt and "Swapping lids does not move the bugs inside." in sft_txt
        bp = json.loads(Path(exp["paths"]["blueprints_json"]).read_text(encoding="utf-8"))
        assert "synth:world_track" in bp["families"]
        ov_exp = json.loads(Path(exp["paths"]["mix_overrides_json"]).read_text(encoding="utf-8"))
        assert "real:smoltalk2_think-train.txt" in ov_exp["overrides"]

        st, raw = _req(f"/api/annotations/{ann_id}", "DELETE")
        assert st == 200 and json.loads(raw)["ok"] is True

        # 8. Multi-turn conversation authoring, /api/real/record, and multi-turn SFT export
        st, raw = _req("/api/annotations", "POST", {
            "family_id": "real:smoltalk2_chat-train.txt",
            "source_type": "real",
            "source_ref": {"file": "mix18/train/smoltalk2_chat-train.txt", "record_idx": 0, "mode": "conversation"},
            "turns": [
                {
                    "prompt": "I'm feeling really hot today. Is it a heat wave?",
                    "unified_think": "User asks about local weather. Do I know their location? No, ask first.",
                    "unified_answer": "I can check if you tell me your city.",
                    "want_think": "always",
                },
                {
                    "prompt": "I'm in Austin.",
                    "unified_think": "User gave Austin, but I run offline without live internet weather data. Be honest.",
                    "unified_answer": "Actually, I run offline and can't check live weather in Austin—stay hydrated though!",
                    "want_think": "always",
                },
            ],
        })
        assert st == 201
        mt_ann = json.loads(raw)["annotation"]
        assert mt_ann["n_turns"] == 2 and len(mt_ann["turns"]) == 2
        st, raw = _req("/api/export", "POST", {})
        exp2 = json.loads(raw)["export"]
        sft2 = Path(exp2["paths"]["sft_txt"]).read_text(encoding="utf-8")
        assert "<|user|>\nI'm in Austin." in sft2 and "run offline" in sft2
        if (studio.data_root / "mix18/train/smoltalk2_chat-train.txt").exists():
            st, raw = _req("/api/real/record?file=mix18/train/smoltalk2_chat-train.txt&record_idx=0&how=qa")
            rr = json.loads(raw)
            assert st == 200 and len(rr["turns"]) >= 2 and rr["record_annotation"]["id"] == mt_ann["id"]

        # 9. Interleaved <think> -> tool call -> <res|err> -> post-tool <think> -> answer
        st, raw = _req("/api/synthetics/sample?task=read&n=2&seed=17&split=train")
        rd_syn = json.loads(raw)
        assert st == 200 and any(len(s.get("tool_calls") or []) >= 1 for s in rd_syn["samples"] if "tool_calls" in s)

        st, raw = _req("/api/lint", "POST", {
            "prompt": "I'm in Austin, TX",
            "think": "User gave Austin, TX. Look up current local weather.",
            "answer": "Yes, Austin has a heat advisory (103F until 8 PM).",
            "want_think": "always",
            "tool_calls": [{
                "op": "weather",
                "args": "Austin, TX",
                "body": "",
                "ok": True,
                "result": "103F, excessive heat warning until 8 PM",
                "post_think": "Confirmed 103F heat warning in Austin. Answer clearly and suggest staying hydrated.",
            }],
        })
        tl = json.loads(raw)
        assert st == 200 and tl["status"] == "clean" and tl["n_tool_calls"] == 1
        assert len(tl["post_think_toks"]) == 1 and tl["post_think_toks"][0] > 0
        assert any(i["code"] == "planned_tool_op" for i in tl["issues"])

        # Linter catches >6 tool calls and protocol tag leaks inside post_think
        st, raw = _req("/api/lint", "POST", {
            "prompt": "Check files",
            "think": "Check files.",
            "answer": "Done.",
            "want_think": "always",
            "tool_calls": [{"op": "ls", "args": "", "ok": True, "result": "a.txt", "post_think": "Call <read> now"}] * 7,
        })
        tl_bad = json.loads(raw)
        bad_codes = {i["code"] for i in tl_bad["issues"]}
        assert tl_bad["status"] == "error" and "too_many_calls" in bad_codes and "dsl_leak" in bad_codes

        st, raw = _req("/api/annotations", "POST", {
            "family_id": "real:smoltalk2_chat-train.txt",
            "source_type": "real",
            "source_ref": {"file": "mix18/train/smoltalk2_chat-train.txt", "record_idx": 0, "mode": "conversation"},
            "turns": [
                {
                    "prompt": "I'm feeling really hot today. Is it a heat wave?",
                    "unified_think": "User asks about local weather. Do I know their location? No, ask first.",
                    "unified_answer": "I can check your local weather if you tell me where you are.",
                    "want_think": "always",
                },
                {
                    "prompt": "I'm in Austin, TX.",
                    "unified_think": "User gave Austin, TX. Look up current local weather.",
                    "tool_calls": [{
                        "op": "weather",
                        "args": "Austin, TX",
                        "ok": True,
                        "result": "103F, excessive heat warning until 8 PM",
                        "post_think": "Confirmed excessive heat warning in Austin. Warn them and advise hydration.",
                    }],
                    "unified_answer": "Yes — Austin is under an excessive heat warning (103°F until 8 PM). Stay hydrated and indoors if you can.",
                    "want_think": "always",
                },
            ],
        })
        assert st == 201
        tc_ann = json.loads(raw)["annotation"]
        assert tc_ann["n_turns"] == 2 and tc_ann["n_tool_calls"] == 1
        st, raw = _req("/api/export", "POST", {})
        exp3 = json.loads(raw)["export"]
        sft3 = Path(exp3["paths"]["sft_txt"]).read_text(encoding="utf-8")
        assert "<|call:weather|>Austin, TX<|/call|>" in sft3
        assert "<|res|>103F, excessive heat warning until 8 PM<|/res|>" in sft3
        bp3 = json.loads(Path(exp3["paths"]["blueprints_json"]).read_text(encoding="utf-8"))
        saved_ex = next(e for e in bp3["families"]["real:smoltalk2_chat-train.txt"]["exemplars"] if e["id"] == tc_ann["id"])
        assert saved_ex["n_tool_calls"] == 1
        assert "<weather> Austin, TX <end>" in saved_ex["turns"][1]["wire_preview"]

        # Custom procedural generators (fractions & spelling) registered and live-sampled
        st, raw = _req("/api/synthetics")
        assert st == 200
        synth_names = {t["name"] for t in json.loads(raw)["tasks"]}
        assert {"fractions", "spelling"} <= synth_names
        for name in ("fractions", "spelling"):
            for sp in ("train", "held"):
                st, raw = _req(f"/api/synthetics/sample?task={name}&n=4&seed=42&split={sp}")
                assert st == 200
                payload = json.loads(raw)
                assert payload["task"]["name"] == name
                assert len(payload["samples"]) == 4
                for s in payload["samples"]:
                    assert s["split"] == sp
                    assert s["prompt"] and s["answer"]
                    assert s["lint"]["status"] == "clean", (name, sp, s)
    finally:
        httpd.shutdown()
        httpd.server_close()
