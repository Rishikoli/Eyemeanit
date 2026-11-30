import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import prompt as P  # noqa: E402
from eyemeanit.abbreviate import normalize  # noqa: E402

ROW = {"context": ["Do you want some tea?"], "typed": "nsp", "lang": "en"}
POOL = P.load_pool(str(ROOT / "data/prompt_pool/pool.jsonl"))


def test_zeroshot_is_exactly_the_finetuned_prompt():
    assert P.build_ladder_messages(ROW, "zeroshot") == P.build_tuned_messages(ROW)


def test_nshot_counts_and_order():
    for n in (0, 1, 3, 5, 10, 20):
        msgs = P.build_ladder_messages(ROW, "nshot", n, POOL)
        assert len(msgs) == 1 + 2 * n + 1
    assert P.build_ladder_messages(ROW, "nshot", 5, POOL) == P.build_messages(ROW)   # P1 at n=5 = old baseline


def test_keyboard_prompt_has_the_neighbour_table():
    sys_text = P.build_ladder_messages(ROW, "keyboard")[0]["content"]
    assert "n: b h j m" in sys_text and "don't" in sys_text


def test_retrieval_picks_similar_same_language_examples():
    ex = P.retrieve(ROW, POOL, 8)
    assert len(ex) == 8 and all(e["lang"] == "en" for e in ex)
    hindi = P.retrieve({"context": ["Chai piyoge?"], "typed": "hc", "lang": "hinglish"}, POOL, 4)
    assert all(e["lang"] == "hinglish" for e in hindi)


def test_pool_never_shows_a_held_out_phrase():
    held = set()
    for f in ("data/gate/gate.jsonl", "data/gate/context_flip.jsonl"):
        for line in (ROOT / f).read_text().splitlines():
            r = json.loads(line)
            held |= {normalize(r["target"]), normalize(r.get("partner") or "")}
    for r in POOL:
        assert not ({normalize(c) for c in r["answer"]["candidates"]} | {normalize(r["target"])}) & held
