"""Tests for `train.py --config PATH` canonical JSON training configuration."""
import json
from pathlib import Path

import pytest

import train

HERE = Path(__file__).resolve().parent.parent
CFG_PATH = HERE / "configs" / "train.json"


def test_canonical_train_json_loads_and_matches_cli():
    a_cfg = train.parse_args(["--config", str(CFG_PATH), "--steps", "10000", "--seed", "3070"])
    a_cli = train.parse_args([
        "--stories", "data/mix/mix18b-train.json",
        "--stories-eval", "data/mix/mix17-valid.txt",
        "--unigram", "runs/diag/words/unigram24k-mix18.json",
        "--held", "",
        "--batch-tokens", "24576", "--grad-accum", "2",
        "--gpu-gb", "11.0", "--workers", "2", "--compile-workers", "1", "--swap", "64",
        "--d", "384", "--dw", "384", "--n-head", "8", "--head", "64", "--kv-heads", "8",
        "--n-pre", "3", "--n-loop", "3", "--coda", "2", "--coda-n-head", "12", "--coda-kv-heads", "12",
        "--mlp", "1152", "--loop-mlp", "1536", "--coda-mlp", "1536",
        "--id-dim", "64", "--untied-vocab", "--mem-pre-loop",
        "--simple-hc", "--loopback", "--pass-attn", "64", "--pass-attn-heads", "4",
        "--anchor", "--lanes", "16", "--lane-k", "6",
        "--chunk", "512", "--point", "64", "--point-rope", "0",
        "--point-pos", "--point-pos-cap", "1.5", "--point-pos-drop", "0.2",
        "--point-span", "--point-span-mono", "--point-mid", "--point-ctx", "--aim-mlp", "64",
        "--point-vis", "--point-vis-cap", "1.0",
        "--halt-best", "--halt-delta", "--step-gate", "64", "--step-gate-dx",
        "--attn-gate", "--v-res", "--loop-mid-kv", "--pre-canon",
        "--explore-mode", "p2", "--ponder-calm", "0.005", "--explore-ent", "0.2", "--explore-rand", "0.03", "--hard-passes", "1",
        "--pass0-full", "stories", "--calm-later", "1", "--calm-focus", "--rand-is", "8", "--gate-drop", "0.5",
        "--step-drop", "0.05", "--whole-drop", "0.08",
        "--dv", "128", "--expand", "4096", "--lex-ent", "2048", "--lex-ent-stage2",
        "--mem-decay", "0.0", "--lex-decay", "0.0", "--set-decay", "0.08",
        "--retro-bind", "128", "--retro-heads", "1", "--mem-read-heads", "2", "--multi-sweep",
        "--read-cost", "2e-4",
        "--p-story", "0.48", "--p-sheet", "0.12", "--p-oov-task", "0.10", "--mix-chat", "0.25", "--no-story-says",
        "--think-story", "0.75", "--oow-weight", "4", "--oow-ctx-norm",
        "--task-zloss-s1", "5e-5", "--task-zloss", "2e-4", "--point-ls", "0.05", "--aim-drop", "0.1",
        "--reach", "36", "--flex", "--lens", "1024", "2048", "4096", "4096", "--story-max", "4096",
        "--lr", "1.5e-3", "--lr-adam", "2.1e-3", "--wd-muon", "0.08", "--warmup", "200",
        "--steps", "10000", "--seed", "3070",
    ])
    d_cfg = {k: v for k, v in vars(a_cfg).items() if k != "config"}
    d_cli = {k: v for k, v in vars(a_cli).items() if k != "config"}
    assert d_cfg == d_cli, f"diff: {[(k, d_cfg[k], d_cli[k]) for k in d_cfg if d_cfg[k] != d_cli[k]]}"


def test_config_cli_override_and_unknown_key_error(tmp_path):
    # CLI overrides JSON (including BooleanOptionalAction & lists)
    a = train.parse_args([
        "--config", str(CFG_PATH),
        "--coda", "3", "--coda-n-head", "8", "--coda-kv-heads", "8", "--coda-mlp", "1152",
        "--story-says", "--lens", "512", "1024",
    ])
    assert a.coda == 3 and a.coda_n_head == 8 and a.coda_kv_heads == 8 and a.coda_mlp == 1152
    assert a.story_says is True
    assert a.lens == [512, 1024]

    # Layered configs: second overrides first
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"_comment": "override", "coda": 3, "lr": 1e-3}))
    a2 = train.parse_args(["--config", str(CFG_PATH), "--config", str(ov)])
    assert a2.coda == 3 and a2.lr == 1e-3

    # Unknown keys raise loudly
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_a_real_flag": 123}))
    with pytest.raises(ValueError, match="not_a_real_flag"):
        train.parse_args(["--config", str(bad)])
