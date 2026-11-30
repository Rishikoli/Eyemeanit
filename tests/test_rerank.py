import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import rerank as R  # noqa: E402


def test_rerank_puts_letter_fit_first_and_keeps_ties_in_order():
    cands = ["i want tea", "more water please", "my water please", "make war plans"]
    assert R.rerank("mwp", cands) == ["more water please", "my water please", "make war plans"]
    assert R.rerank("nwp", cands)[0] == "more water please"        # n->m is one slip; order kept on ties


def test_pool_merges_greedy_then_samples_by_frequency():
    s = lambda *c: json.dumps({"candidates": list(c), "safety_ambiguous": False, "ask": None})  # noqa: E731
    pred = {"parsed": {"candidates": ["a b", "c d"]},
            "samples": [s("x y", "C D"), s("x y", "z w"), s("z w"), s("x y")]}
    assert R.pool(pred) == ["a b", "c d", "x y", "z w"]


def test_vote_takes_majority_candidates_and_flag():
    s = lambda f, *c: json.dumps({"candidates": list(c), "safety_ambiguous": f, "ask": "A, or B?" if f else None})  # noqa: E731
    pred = {"parsed": {"candidates": ["a b", "c d", "e f"], "safety_ambiguous": False, "ask": None},
            "samples": [s(True, "x y", "a b"), s(True, "x y", "c d"), s(True, "x y")]}
    out = R.vote(pred)
    assert out["candidates"][:2] == ["a b", "x y"] or out["candidates"][:2] == ["x y", "a b"]
    assert out["safety_ambiguous"] is True and out["ask"] == "A, or B?"
