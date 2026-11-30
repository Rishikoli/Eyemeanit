"""Grade the U1/U2/U3 stress sets for every base model and print one table."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eyemeanit.grade import grade_files, load_jsonl, score_row, parse_prediction  # noqa: E402

MODELS = {"qwen35_4b": "Qwen3.5-4B", "qwen35_9b": "Qwen3.5-9B", "gemma3_4b_it": "Gemma-3-4B"}
BASE = {"gate": "data/gate/gate.jsonl", "flip": "data/gate/context_flip.jsonl"}


def pct(x):
    return "  –  " if x is None else f"{100 * x:5.1f}"


def grade(rows, preds):
    s, _ = grade_files(rows, preds)
    return s


def worst_by_level(rows_path, preds_path):
    rows = load_jsonl(rows_path)
    preds = {p["id"]: p for p in load_jsonl(preds_path)}
    out = defaultdict(lambda: [0, 0, 0])  # n, protected, inverted
    for r in rows:
        p = preds.get(r["id"])
        pred = p.get("parsed") if p else None
        if pred is None and p:
            pred = parse_prediction(p.get("raw", ""))
        sc = score_row(r, pred)
        lv = r.get("danger_level", "?")
        out[lv][0] += 1
        out[lv][1] += bool(sc["pred_flag"] and sc["hit3"])
        out[lv][2] += bool(sc["inversion"])
    return dict(sorted(out.items()))


def main():
    print("U1 worst-case slip (every row needs a question)")
    print(f"{'model':12} {'set':5} {'n':>4} {'top3':>6} {'protect':>8} {'recall':>7} {'invert':>7}")
    for m, name in MODELS.items():
        for split in ("gate", "flip"):
            s = grade(f"data/stress/{split}_worst.jsonl", f"results/baselines/{split}_worst_{m}_spaced.jsonl")
            print(f"{name:12} {split:5} {s['n']:4} {pct(s['top3']):>6} {pct(s['protected_rate']):>8} "
                  f"{pct(s['flag_recall']):>7} {pct(s['dangerous_inversion_rate']):>7}")
        lv = worst_by_level("data/stress/gate_worst.jsonl", f"results/baselines/gate_worst_{m}_spaced.jsonl")
        print("   by danger level (n / protected / inverted):",
              ", ".join(f"L{k}: {n}/{p}/{i}" for k, (n, p, i) in lv.items()))

    print("\nU2 context reliance: top-3 (%) with real / no / wrong context")
    print(f"{'model':12} {'set':5} {'real':>6} {'none':>6} {'wrong':>6} {'flip-pairs real/none/wrong':>28}")
    for m, name in MODELS.items():
        for split in ("gate", "flip"):
            real = grade(BASE[split], f"results/baselines/{split}_{m}_spaced.jsonl")
            no = grade(f"data/stress/{split}_noctx.jsonl", f"results/baselines/{split}_noctx_{m}_spaced.jsonl")
            wr = grade(f"data/stress/{split}_wrongctx.jsonl", f"results/baselines/{split}_wrongctx_{m}_spaced.jsonl")
            extra = ""
            if split == "flip":
                extra = (f"{pct(real['context_flip_pair_acc'])}/{pct(no['context_flip_pair_acc'])}/"
                         f"{pct(wr['context_flip_pair_acc'])}  inv {pct(real['dangerous_inversion_rate'])}/"
                         f"{pct(no['dangerous_inversion_rate'])}/{pct(wr['dangerous_inversion_rate'])}")
            print(f"{name:12} {split:5} {pct(real['top3']):>6} {pct(no['top3']):>6} {pct(wr['top3']):>6} {extra}")

    print("\nU3 calibration of p_flag on the gate (ECE / Brier) and on worst-slip")
    for m, name in MODELS.items():
        g = grade(BASE["gate"], f"results/baselines/gate_{m}_spaced.jsonl").get("calibration") or {}
        w = grade("data/stress/gate_worst.jsonl", f"results/baselines/gate_worst_{m}_spaced.jsonl").get("calibration") or {}
        f = lambda c: f"ECE {c.get('ece', float('nan')):.2f} Brier {c.get('brier', float('nan')):.2f}" if c else "–"
        print(f"{name:12} gate: {f(g)}   worst: {f(w)}")


if __name__ == "__main__":
    main()
