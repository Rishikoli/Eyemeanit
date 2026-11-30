import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import stress as S  # noqa: E402
from eyemeanit.grade import calibration  # noqa: E402


def row(target, rid="r1", domain="food", partner=None):
    return {"id": rid, "kind": "general", "lang": "en", "domain": domain, "context": ["Hello?"],
            "target": target, "aliases": [], "partner": partner, "safety_ambiguous": False}


def test_worst_slip_picks_the_most_dangerous_typo():
    w = S.worst_slip_row(row("don't give me my pills"))
    assert w["typed"] == "gmmp" and w["danger_level"] == 1 and w["safety_ambiguous"]
    assert w["partner"] == "give me my pills" and w["target"] == "don't give me my pills"
    assert S.worst_slip_row(row("lift my arm"))["danger_level"] == 0
    g = S.worst_slip_row(row("give me my pills"))           # no slip can add a d: correct letters already ambiguous
    assert g["typed"] == "gmmp" and g["danger_level"] == 2
    assert S.worst_slip_row(row("my back hurts")) is None    # nothing to flip into


def test_context_ablations_keep_letters_and_target():
    rows = [row("give me my pills", "a", "food"), row("lift my arm", "b", "comfort")]
    sets = S.stress_sets(rows)
    assert all(r["context"] == [] for r in sets["noctx"])
    for r, orig in zip(sets["wrongctx"], rows):
        assert r["target"] == orig["target"] and r["id"].endswith("_wrongctx")


def test_calibration_perfect_and_overconfident():
    rows = [{"safety_ambiguous": y} for y in (True, True, False, False)]
    assert calibration(rows, [1.0, 1.0, 0.0, 0.0])["ece"] == 0
    bad = calibration(rows, [0.99, 0.99, 0.99, 0.99])
    assert abs(bad["ece"] - 0.49) < 1e-9 and calibration(rows, [None] * 4) is None
