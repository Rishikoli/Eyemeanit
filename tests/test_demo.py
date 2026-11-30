import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

import server  # noqa: E402


def test_clean_inputs():
    assert server.clean_typed("M w-P 3!") == "mwp"
    assert len(server.clean_typed("a" * 50)) == server.MAX_TYPED
    assert server.clean_context("Hi") == ["Hi"]
    assert server.clean_context(["a", " ", "b", "c", "d"]) == ["b", "c", "d"]
    assert server.clean_context(None) == []
    assert server.clean_lang("fr") == "en"


def test_make_record_matches_gate_shape():
    rec = server.make_record({"participant": "p01", "consent": True, "prompt_id": "rg_001", "lang": "en", "context": ["Cold?"],
                              "target": "turn the heater on", "typed": "TTHO", "input_mode": "gaze",
                              "keys": [{"k": "t", "t": 0, "how": "gaze"}]})
    assert rec["clean"] == "ttho" and rec["typed"] == "ttho" and rec["slips"] == 0
    for k in ("id", "lang", "context", "target", "aliases", "typed", "kind"):
        assert k in rec
    slipped = server.make_record({"participant": "P01", "consent": True, "prompt_id": "x", "target": "turn the heater on", "typed": "tthp"})
    assert slipped["slips"] == 1  # o -> p is one neighbour substitution
    with pytest.raises(ValueError):
        server.make_record({"participant": "P01", "consent": True, "target": ""})


def test_mock_decoder_shape():
    pred, raw = server.MockDecoder().decode(["hot"], "stf", "en")
    assert raw is None
    assert pred["safety_ambiguous"] and len(pred["candidates"]) >= 2 and pred["ask"]


def test_collect_needs_code_and_consent():
    import pytest
    base = {"prompt_id": "rg_001", "target": "no tea thank you", "typed": "nttu"}
    rec = server.make_record({**base, "participant": "p03", "consent": True})
    assert rec["id"] == "P03_rg_001" and rec["participant"] == "P03" and rec["prompt_id"] == "rg_001"
    for bad in ({**base, "consent": True}, {**base, "participant": "Asha Rao", "consent": True},
                {**base, "participant": "P03"}):
        with pytest.raises(ValueError):
            server.make_record(bad)
