"""Tests for `train.py --config PATH` canonical JSON training configuration."""
import json
from pathlib import Path

import pytest

import train

HERE = Path(__file__).resolve().parent.parent
CFG_PATH = HERE / "configs" / "train.json"


def test_canonical_train_json_loads_cleanly():
    raw = json.loads(CFG_PATH.read_text())
    expected = {k: v for k, v in raw.items() if not k.startswith("_")}
    a = train.parse_args(["--config", str(CFG_PATH), "--steps", "10000", "--seed", "3070"])
    train.resolve_runtime(a)
    got = vars(a)
    for k, v in expected.items():
        assert got[k] == v, f"config key {k!r}: expected {v!r}, got {got[k]!r}"
    assert a.steps == 10000 and a.seed == 3070
    assert a.n_head == 8 and a.head == 128 and a.kv_heads == 4
    assert a.coda_n_head == 8 and a.coda_kv_heads == 4
    assert a.lr == pytest.approx(1e-3) and a.lr_adam == pytest.approx(1.2e-3) and a.wd_muon == pytest.approx(0.02)


def test_config_cli_override_layering_and_unknown_key_error(tmp_path):
    raw = json.loads(CFG_PATH.read_text())
    flipped_says_flag = "--story-says" if not raw.get("story_says", True) else "--no-story-says"

    # CLI overrides JSON (including BooleanOptionalAction & lists)
    a = train.parse_args([
        "--config", str(CFG_PATH),
        "--lr", "9e-4", flipped_says_flag, "--lens", "512", "1024",
    ])
    assert a.lr == pytest.approx(9e-4)
    assert a.story_says is (flipped_says_flag == "--story-says")
    assert a.lens == [512, 1024]

    # Layered configs: second overrides first
    ov = tmp_path / "ov.json"
    ov.write_text(json.dumps({"_comment": "override", "lr": 8e-4, "warmup": 50}))
    a2 = train.parse_args(["--config", str(CFG_PATH), "--config", str(ov)])
    assert a2.lr == pytest.approx(8e-4) and a2.warmup == 50

    # Unknown keys raise loudly
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_a_real_flag": 123}))
    with pytest.raises(ValueError, match="not_a_real_flag"):
        train.parse_args(["--config", str(bad)])


def test_shared_train_builders_match_canonical_json():
    from slm.model import SLM
    from slm.tok import Vocab

    a = train.parse_args(["--config", str(CFG_PATH), "--d", "64", "--n-head", "4", "--head", "16", "--kv-heads", "4",
                          "--coda-n-head", "4", "--coda-kv-heads", "4", "--mlp", "128", "--loop-mlp", "128", "--coda-mlp", "128",
                          "--moe-dim", "64", "--moe-shared", "64", "--loop-split-gates", "16",
                          "--n-pre", "1", "--n-loop", "1", "--coda", "1", "--expand", "64", "--lex-ent", "64", "--dv", "32", "--retro-bind", "32"])
    dswap = train.resolve_runtime(a)
    tok = Vocab(["alpha", "beta", "gamma"])
    cfg = train.build_config(a, tok, second=True, default_swap=dswap)
    m = SLM(cfg)
    train.configure_model(m, a, "cpu", compile_model=False)
    opt, _, lr_adam, wd_muon = train.build_optimizer(m, a, "cpu")
    assert m.mem.one_back is True and m.thin_mlp is True and m.thin_fed is True and m.mem.half is True
    assert m.mem.fast_crowd is True and m.mem.fast_near is True and m.HARD_PASSES == a.hard_passes
    assert lr_adam == pytest.approx(a.lr_adam) and wd_muon == pytest.approx(a.wd_muon) and opt is not None
