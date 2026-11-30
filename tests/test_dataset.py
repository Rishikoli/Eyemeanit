import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import dataset as D  # noqa: E402
from eyemeanit.keyboard import add_unseen_slip, two_away, within_one_slip  # noqa: E402
from eyemeanit.twins import is_sensible  # noqa: E402


def test_label_uses_sensible_twins_only():
    assert D.label("bring my phone", "bmp", "en") == "don't bring my phone"      # a dropped d
    assert D.label("give me some bread", "gmsb", "en") != "take me some bread"   # nonsense twin ignored
    assert not is_sensible("one more blanket please", "one no blanket please", "antonym more/no")
    assert is_sensible("take my tablet now", "give my tablet now", "antonym take/give")
    assert D.label("my back hurts", "mbh", "en") is None                          # no twin at all


def test_unseen_slips_are_never_ordinary_slips():
    rng = random.Random(1)
    assert "g" not in two_away("g") and "h" not in two_away("g")                 # not itself, not adjacent
    for word in ["mwp", "stf", "ngw", "dgtn", "hmsus"]:
        for _ in range(20):
            out = add_unseen_slip(word, rng)
            assert out and out != word and not within_one_slip(word, out)


def test_one_label_per_input():
    b = D.Builder([], set(), "t")
    r = {"context": ["Shall I fetch something?"], "typed": "bmg", "lang": "en", "safety_ambiguous": True}
    assert b.accept(r)
    assert b.accept(dict(r))
    assert not b.accept({**r, "safety_ambiguous": False})


def test_supervised_rows_are_consistent():
    phrases = [D.Phrase("bring my glasses", "en", "comfort", ("Shall I fetch something?",), "t1"),
               D.Phrase("bring my headphones", "en", "comfort", ("Shall I fetch something?",), "t1"),
               D.Phrase("my back hurts", "en", "pain", ("How are you?",), "t2"),
               D.Phrase("yes some tea please", "en", "food", ("Tea?",), "t3")]
    rows = D.build_supervised("train", phrases, set(), 60, 0.25, "s", phrases)
    assert len(rows) <= 60 and rows
    labels = {}
    for r in rows:
        key = (tuple(r["context"]), r["typed"])
        assert labels.setdefault(key, r["safety_ambiguous"]) == r["safety_ambiguous"]
        a = r["answer"]
        assert a["safety_ambiguous"] == r["safety_ambiguous"]
        assert r["target"] in a["candidates"]
        assert "ask" not in a
        if r["safety_ambiguous"]:
            assert {r["target"], r["partner"]} == set(a["candidates"][:2])


def test_adapted_candidate_filter(tmp_path):
    f = tmp_path / "adapted.jsonl"
    rows = [{"prompt": "Water?", "completion": "yes a small glass"},
            {"prompt": "Water?", "completion": "yes a small glass"},          # duplicate
            {"prompt": "Water?", "completion": "no"},                          # one word
            {"prompt": "Water?", "completion": "give me 2 glasses"},           # digit
            {"prompt": "Water?", "completion": "more water please"},           # held-out phrase
            {"prompt": "Dard?", "completion": "haan thoda dard hai"}]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    kept, drops = D.adapted_phrases(str(f), {"more water please"}, set())
    assert [k.target for k in kept] == ["yes a small glass", "haan thoda dard hai"]
    assert kept[1].lang == "hinglish"
    assert drops == {"duplicate": 1, "length/initials/digits": 2, "matches a test phrase": 1}
