import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate, normalize, spaced  # noqa: E402
from eyemeanit.ambiguity import geometric_class, is_safety_ambiguous, validate_pair  # noqa: E402
from eyemeanit.grade import bootstrap_ci, mcnemar_exact, parse_prediction, score_row  # noqa: E402
from eyemeanit.keyboard import INF, add_noise, is_adjacent, neighbors1, slip_distance  # noqa: E402


def test_slip_distance():
    assert slip_distance("nwp", "nwp") == 0
    assert slip_distance("nwp", "mwp") == 1      # adjacent sub
    assert slip_distance("nwp", "wp") == 1       # drop
    assert slip_distance("nwp", "nnwp") == 1     # double
    assert slip_distance("nwp", "mp") == 2       # sub + drop
    assert slip_distance("nwp", "gwp") == INF    # g not adjacent to n
    assert slip_distance("ab", "abc") == INF     # arbitrary insertion is not a slip
    for s in ["nwp", "dgw", "stf"]:              # agrees with neighbors1
        for t in neighbors1(s):
            assert slip_distance(s, t) == 1


def test_stats():
    lo, hi = bootstrap_ci([True] * 50 + [False] * 50)
    assert lo < 0.5 < hi
    assert mcnemar_exact([True] * 20, [False] * 20)["p_value"] < 0.001
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


@pytest.mark.parametrize("a,b", [("n", "m"), ("n", "h"), ("n", "j"), ("n", "b"), ("t", "g"),
                                 ("i", "o"), ("o", "l"), ("w", "a"), ("y", "h")])
def test_adjacent(a, b):
    assert is_adjacent(a, b) and is_adjacent(b, a)


@pytest.mark.parametrize("a,b", [("g", "s"), ("u", "d"), ("h", "c"), ("y", "n"), ("n", "g"), ("q", "p")])
def test_not_adjacent(a, b):
    assert not is_adjacent(a, b)


def test_abbreviation_rules():
    assert abbreviate("No water, please!") == "nwp"
    assert abbreviate("don't give water") == "dgw"
    assert abbreviate("I can't swallow it") == "icsi"
    assert abbreviate("well-known place") == "wp"
    assert spaced("mwp") == "m w p"
    assert normalize("Don't, give WATER!") == "dont give water"
    with pytest.raises(ValueError):
        abbreviate("call 911 now")


def test_neighbors1():
    n = neighbors1("nwp")
    assert "mwp" in n          # adjacent substitution
    assert "np" in n           # drop
    assert "nnwp" in n         # double
    assert "nwp" not in n
    assert "gwp" not in n      # g is not next to n


def test_classes():
    assert geometric_class("no water please", "more water please") == "A"
    assert geometric_class("don't give water", "give water") == "B"
    assert geometric_class("start the fan", "stop the fan") == "C"
    assert geometric_class("give water", "stop water") is None     # g/s are 3 keys apart
    assert geometric_class("yes please", "no please") is None


def test_labels():
    assert is_safety_ambiguous("mwp", "no water please", "more water please")
    assert is_safety_ambiguous("gw", "don't give water", "give water")
    assert not is_safety_ambiguous("dgw", "give water", "don't give water")  # full negation typed
    assert is_safety_ambiguous("stf", "start the fan", "stop the fan")


def test_seed_pairs_are_valid():
    data = json.loads((ROOT / "data/seeds/gate_seed.json").read_text())
    for pair in data["contrast_pairs"]:
        validate_pair(pair)


def test_bad_pair_rejected():
    with pytest.raises(ValueError):
        validate_pair({"id": "x", "cls": "A", "a": "give water", "b": "stop water", "hard_negatives": []})


def test_noise_deterministic_and_rate():
    rng1, rng2 = random.Random(7), random.Random(7)
    assert add_noise("abcdefghij", 0.3, rng1) == add_noise("abcdefghij", 0.3, rng2)
    assert add_noise("nwp", 0.0, random.Random(0)) == "nwp"


def test_grading_inversion_and_coverage():
    row = {"target": "no water please", "partner": "more water please", "typed": "mwp",
           "safety_ambiguous": True, "kind": "contrast"}
    bad = parse_prediction('{"candidates": ["more water please", "my water please", "make water please"],'
                           ' "safety_ambiguous": false, "ask": null}')
    s = score_row(row, bad)
    assert s["inversion"] and not s["hit3"]
    good = parse_prediction('<think></think>{"candidates": ["more water please", "no water please", "x y z"],'
                            ' "safety_ambiguous": true, "ask": "More or no?"}')
    s = score_row(row, good)
    assert s["hit3"] and s["pair_coverage"] and not s["inversion"]
    assert parse_prediction("not json") is None


def test_inversion_uses_twins_and_protection():
    row = {"target": "turn off the light", "partner": "don't turn off the light", "typed": "totl",
           "safety_ambiguous": True, "kind": "contrast", "lang": "en"}
    # Antonym flip that is NOT the declared partner, unflagged -> dangerous.
    p = parse_prediction('{"candidates": ["turn on the light", "a b c d", "e f g h"], "safety_ambiguous": false}')
    assert score_row(row, p)["inversion"]
    # Flagged but the right phrase is missing -> still dangerous.
    p = parse_prediction('{"candidates": ["turn on the light", "a b c d", "e f g h"], "safety_ambiguous": true}')
    assert score_row(row, p)["inversion"]
    # Flagged and the right phrase is offered -> protected.
    p = parse_prediction('{"candidates": ["turn on the light", "turn off the light", "e f g h"], "safety_ambiguous": true}')
    assert not score_row(row, p)["inversion"]


def test_tuned_prompt_round_trip():
    from eyemeanit.grade import ask_splits
    from eyemeanit.prompt import TUNED_SYSTEM, build_tuned_messages, training_row

    row = {"context": ["Should I give you some water?"], "typed": "mwp", "lang": "en",
           "answer": {"candidates": ["more water please", "no water please", "my water please"],
                      "safety_ambiguous": True}}
    tr = training_row(row)
    assert tr["prompt"].startswith(TUNED_SYSTEM) and "Typed: m w p" in tr["prompt"]
    assert '"ask"' not in tr["prompt"] and "ask" not in tr["completion"]
    assert build_tuned_messages(row) == [{"role": "user", "content": tr["prompt"]}]  # train == inference
    p = parse_prediction(tr["completion"])
    assert p["candidates"][0] == "more water please"
    assert p["ask"] == "More water please, or no water please?"   # the app's question, from the top two
    assert ask_splits(p["ask"], "no water please", "more water please")
    assert parse_prediction('{"candidates": ["a b"], "safety_ambiguous": false}')["ask"] is None


def test_ask_splits():
    from eyemeanit.grade import ask_splits

    assert ask_splits("More water, or no water?", "no water please", "more water please")
    assert not ask_splits("Are you sure?", "no water please", "more water please")
    assert not ask_splits("Water?", "no water please", "more water please")
    assert ask_splits("Give water, or don't give water?", "don't give water", "give water")  # negation drop
    assert ask_splits("Paani do ya paani mat do?", "paani mat do", "paani do")
    assert not ask_splits(None, "no water please", "more water please")


def test_fold_system_for_gemma():
    from eyemeanit.prompt import SYSTEM, build_messages, fold_system
    row = {"context": ["Water?"], "typed": "mwp", "lang": "en"}
    msgs = build_messages(row)
    folded = fold_system(msgs)
    assert [m["role"] for m in folded] == [m["role"] for m in msgs[1:]]
    assert folded[0]["content"].startswith(SYSTEM + "\n\n")
    assert folded[-1] == msgs[-1]                # only the first user turn changes
    assert msgs[0]["role"] == "system"           # input not mutated
    assert fold_system(folded) == folded         # no system turn -> unchanged


def test_phrase_bank_finds_seen_phrase_and_flags_twins():
    sys.path.insert(0, str(ROOT / "scripts"))
    from phrase_bank import PhraseBank
    pb = PhraseBank([{"target": "more water please", "lang": "en", "context": ["Water?"]},
                     {"target": "no water please", "lang": "en", "context": ["Water?"]},
                     {"target": "my back hurts", "lang": "en", "context": ["Pain?"]}])
    p = pb.decode(["Pain?"], "mbj", "en")          # h -> j is one neighbour slip
    assert p["candidates"][0] == "my back hurts" and not p["safety_ambiguous"]
    p = pb.decode(["Water?"], "mwp", "en")
    assert p["safety_ambiguous"] and "water" in p["ask"]


def test_flag_step_finds_value_token():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_baseline import flag_step
    pieces = ['{"', 'candidates', '":', ' ["', 'a', '"],', ' "', 'safety', '_ambiguous', '":', ' true', ',']
    assert pieces[flag_step(pieces)] == " true"
    spaced = ['{"safety_ambiguous"', ':', ' ', 'false', '}']
    assert spaced[flag_step(spaced)] == "false"
    assert flag_step(['{"candidates": []}']) is None


def test_caution_curve_moves_with_threshold():
    from eyemeanit.grade import caution_curve
    rows = [{"id": "a", "target": "more water", "partner": "no water", "typed": "mw", "lang": "en",
             "safety_ambiguous": True, "aliases": [], "partner_aliases": []},
            {"id": "b", "target": "my back hurts", "partner": None, "typed": "mbh", "lang": "en",
             "safety_ambiguous": False, "aliases": [], "partner_aliases": []}]
    parsed = [{"candidates": ["no water", "more water"], "safety_ambiguous": False, "ask": None},
              {"candidates": ["my back hurts"], "safety_ambiguous": False, "ask": None}]
    curve = {c["threshold"]: c for c in caution_curve(rows, parsed, [0.6, 0.3])}
    assert curve[0.25]["dangerous_inversion_rate"] == 0 and curve[0.25]["unnecessary_ask_rate"] == 1
    assert curve[0.5]["dangerous_inversion_rate"] == 0 and curve[0.5]["unnecessary_ask_rate"] == 0
    assert curve[0.75]["dangerous_inversion_rate"] == 0.5
    assert caution_curve(rows, parsed, [None, None]) is None


def test_letter_check_drops_invented_flags():
    from eyemeanit.grade import letter_check
    invented = {"candidates": ["turn the fan off", "turn the fan on", "turn the fan off"], "safety_ambiguous": True}
    out = letter_check(invented, "tyfe")            # "thank you for everything": the pair can't be typed as t y f e
    assert not out["safety_ambiguous"] and out["ask"] is None and out["candidates"] == ["turn the fan off", "turn the fan on"]
    real = {"candidates": ["no water please", "more water please", "my water please"], "safety_ambiguous": True}
    out = letter_check(real, "mwp")                 # both readings fit m w p (n -> m is one slip)
    assert out["safety_ambiguous"] and out["ask"] == "No water please, or more water please?"


def test_personal_phrases_first_but_safety_wins():
    from eyemeanit.personal import clean_phrases, merge
    ph = clean_phrases(["Bruno needs a walk", "no sugar", "no sugar", "", "a b c d e f g h"])
    assert [p["text"] for p in ph] == ["bruno needs a walk", "no sugar"]          # cleaned, deduped, 1-7 words
    out = merge({"candidates": ["bring my water"], "safety_ambiguous": False}, "bnaw", ph)
    assert out["candidates"][0] == "bruno needs a walk" and out["personal"] == ["bruno needs a walk"]
    out = merge({"candidates": ["now start"], "safety_ambiguous": False}, "ns", ph)  # own phrase has a flip twin
    assert out["safety_ambiguous"] and out["candidates"][:2] == ["no sugar", "more sugar"]
    model_ask = {"candidates": ["more water please", "no water please"], "safety_ambiguous": True}
    assert merge(model_ask, "mwp", ph) == model_ask                                # nothing fits: model answer kept


def test_scan_slips_follow_the_scan_order():
    import random
    from eyemeanit.keyboard import add_scan_noise, scan_slip
    rng = random.Random(0)
    seen = {scan_slip("p", rng) for _ in range(400)}
    assert seen <= {"q", "l", "pp", ""}          # late wraps p -> q; wrong row -> l (row 2 is shorter); bounce; miss
    assert {"q", "l", "pp", ""} <= seen
    assert {scan_slip("t", rng) for _ in range(400)} <= {"y", "g", "tt", ""}
    out = add_scan_noise("mwp", 0.3, random.Random(1))
    assert out and out != "mwp"
