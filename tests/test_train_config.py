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
    ov.write_text(json.dumps({"_comment": "override", "lr": 1e-3, "warmup": 50}))
    a2 = train.parse_args(["--config", str(CFG_PATH), "--config", str(ov)])
    assert a2.lr == pytest.approx(1e-3) and a2.warmup == 50

    # Unknown keys raise loudly
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not_a_real_flag": 123}))
    with pytest.raises(ValueError, match="not_a_real_flag"):
        train.parse_args(["--config", str(bad)])
