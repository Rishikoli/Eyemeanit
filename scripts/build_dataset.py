"""Build every EyeMeanIt split into data/build/ (PLAN.md section 5). Deterministic for a given --seed.

Step 1, before Adaptive Data (writes the upload of TRAIN templates only; val and test never go up):
  python scripts/build_dataset.py --adaption-upload-only
Step 2, after Adaptive Data (its output rows become candidate phrases, filtered by Python):
  python scripts/build_dataset.py --train-candidates adaption_runs/<run>/adapted.jsonl
Without --train-candidates the train split uses the expanded train seeds alone (useful for a pilot).
Then always:
  python scripts/check_splits.py

Outputs
  train.jsonl, val.jsonl                 rows + `answer` (code-built labels)
  train_upload.jsonl, val_upload.jsonl   {"prompt", "completion"} for AutoScientist raw mode (prompt.py)
  test_id.jsonl (p=0.15), test_ood_domain.jsonl (emergency, p=0.15), test_ood_noise.jsonl (p=0.25),
  test_unseen_slips.jsonl, curve/test_id_pXX.jsonl (every p),
  stress/test_id_{worst,noctx,wrongctx}.jsonl (U1/U2, eyemeanit/stress.py), stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit import dataset as D  # noqa: E402
from eyemeanit.prompt import training_row  # noqa: E402

OUT = ROOT / "data/build"


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def describe(rows: list[dict]) -> dict:
    n = len(rows) or 1
    return {
        "rows": len(rows),
        "kinds": dict(Counter(r["kind"] for r in rows)),
        "langs": dict(Counter(r["lang"] for r in rows)),
        "ambiguous_rate": round(sum(r["safety_ambiguous"] for r in rows) / n, 3),
        "with_slip_rate": round(sum(r["typed"] != r["clean"] for r in rows) / n, 3),
        "templates": len({r["template_id"] for r in rows}),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seeds", default=str(ROOT / "data/seeds/test_seeds.json"))
    ap.add_argument("--train-candidates", default=None, help="Adaptive Data output JSONL (prompt/completion)")
    ap.add_argument("--adaption-upload-only", action="store_true")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--contrast-frac", type=float, default=0.25)
    ap.add_argument("--clean", action="store_true",
                    help="clean ablation: 0%% noise and no ambiguity labels, same phrases and row count")
    ap.add_argument("--v3", action="store_true",
                    help="v2 + Adaptive Data context-flip pairs (data/seeds/train_flip_adapted.json), "
                         "up to --max-flip-rows training flip rows")
    ap.add_argument("--max-flip-rows", type=int, default=600)
    ap.add_argument("--flip-noisy", type=int, default=0,
                    help="v4: extra slipped forms per flip side that still fit both readings")
    ap.add_argument("--v2", action="store_true",
                    help="v2 answers: only candidates within 2 slips of the typed letters (1-3), v2 prompt")
    ap.add_argument("--seed", default="eyemeanit-v1")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    test_path = Path(args.test_seeds)

    train_ph, val_ph = D.train_val_phrases()
    if args.adaption_upload_only:
        rows = [{"prompt": " | ".join(ph.context), "completion": ph.target, "lang": ph.lang,
                 "domain": ph.domain, "template_id": ph.template_id} for ph in train_ph]
        write(out / "adaption_seed_upload.jsonl", rows)
        print(f"wrote {len(rows)} train-template rows to {out / 'adaption_seed_upload.jsonl'} "
              f"(val templates held back: {len(D.val_template_ids())})")
        return

    args.v2 = args.v2 or args.v3
    version = "v2" if args.v2 else "v1"  # v3 changes only the data, not the answer format or prompt
    flip_items: list[dict] = []
    if args.v2:
        D.FILL_MAX_SLIPS = 2
        D.MEANT_FIRST = True
        flip_items = json.loads((ROOT / "data/seeds/train_flip_seed.json").read_text(encoding="utf-8"))["items"]
    forbidden = D.forbidden_phrases(test_path)
    bad = D.bad_filler_words()
    stats: dict = {"seed": args.seed, "clean_ablation": args.clean, "answer_version": version, "v3": args.v3}

    if args.train_candidates:
        adapted, drops = D.adapted_phrases(args.train_candidates, forbidden, bad)
        stats["adapted_candidates"] = {"kept": len(adapted), "dropped": drops}
        train_ph = train_ph + adapted
    train_ph = [ph for ph in train_ph if D.normalize(ph.target) not in forbidden]
    val_ph = [ph for ph in val_ph if D.normalize(ph.target) not in forbidden]

    bank = train_ph
    if args.clean:
        # Same phrases and row count, but every row typed perfectly and no flags or questions.
        D.TRAIN_P = (0.0,)
    flips_tr = D.build_train_flips("train", flip_items[:-6], forbidden, f"{args.seed}-tflip", bank,
                                   args.flip_noisy) if flip_items else []
    if args.v3:
        import random as _rnd
        extra = json.loads((ROOT / "data/seeds/train_flip_adapted.json").read_text(encoding="utf-8"))["items"]
        more = D.build_train_flips("train", extra, forbidden, f"{args.seed}-aflip", bank, args.flip_noisy)
        _rnd.Random(f"{args.seed}-aflip-cap").shuffle(more)
        flips_tr += more[: max(0, args.max_flip_rows - len(flips_tr))]
        stats["adapted_flip_pairs"] = len(extra)
    flips_va = D.build_train_flips("val", flip_items[-6:], forbidden, f"{args.seed}-vflip", bank) if flip_items else []
    # Same total row count: the flip rows take the place of general rows.
    train = D.build_supervised("train", train_ph, forbidden, args.n_train - len(flips_tr), args.contrast_frac,
                               f"{args.seed}-train", bank)
    val = D.build_supervised("val", val_ph, forbidden, args.n_val - len(flips_va), args.contrast_frac,
                             f"{args.seed}-val", bank)
    if flip_items:
        import random as _r
        train, val = train + flips_tr, val + flips_va
        _r.Random(f"{args.seed}-mix").shuffle(train)
        _r.Random(f"{args.seed}-mix").shuffle(val)
        stats["train_flip_rows"], stats["val_flip_rows"] = len(flips_tr), len(flips_va)
    if args.clean:
        for r in train + val:
            r["typed"], r["safety_ambiguous"] = r["clean"], False
            r["answer"] = {"candidates": r["answer"]["candidates"], "safety_ambiguous": False}
            if r["target"] not in r["answer"]["candidates"]:
                r["answer"]["candidates"] = [r["target"]] + r["answer"]["candidates"][:2]
    suffix = "_clean" if args.clean else ""
    write(out / f"train{suffix}.jsonl", train)
    write(out / f"val{suffix}.jsonl", val)
    write(out / f"train{suffix}_upload.jsonl", [training_row(r, version) for r in train])
    write(out / f"val{suffix}_upload.jsonl", [training_row(r, version) for r in val])
    stats["train"], stats["val"] = describe(train), describe(val)

    if not args.clean:  # test splits do not depend on the training configuration
        by_split, pairs = D.test_material(test_path)
        id_pairs = [p for p in pairs if p.domain != "emergency"]
        ood_pairs = [p for p in pairs if p.domain == "emergency"]
        tests = {
            "test_id": D.build_test("test_id", by_split["test_id"], id_pairs, 0.15, f"{args.seed}-tid", bank),
            "test_ood_domain": D.build_test("test_ood_domain", by_split["test_ood_domain"], ood_pairs, 0.15,
                                            f"{args.seed}-tood", bank, per_template=5),
            "test_ood_noise": D.build_test("test_ood_noise", by_split["test_id"], id_pairs, 0.25,
                                           f"{args.seed}-tnoise", bank, per_template=2),
            "test_unseen_slips": D.build_test("test_unseen_slips", by_split["test_id"], [], 0.0,
                                              f"{args.seed}-tunseen", bank, per_template=2, unseen_slips=True),
            # Switch-scanning slips (cerebral palsy switch users), same templates and slip rate as test_ood_noise
            "test_scan_slips": D.build_test("test_scan_slips", by_split["test_id"], [], 0.25,
                                            f"{args.seed}-tscan", bank, per_template=2, scan_slips=True),
        }
        from eyemeanit.stress import stress_sets  # U1/U2 (PLAN.md section 6)
        for kind, rows in stress_sets(tests["test_id"]).items():
            tests[f"stress/test_id_{kind}"] = rows
        for p in D.CURVE_P:
            tests[f"curve/test_id_p{int(p * 100):02d}"] = D.build_test(
                "test_id", by_split["test_id"], id_pairs, p, f"{args.seed}-curve{p}", bank)
        for name, rows in tests.items():
            write(out / f"{name}.jsonl", rows)
            if not name.startswith(("curve/", "stress/")):
                stats[name] = describe(rows)

    (out / f"stats{suffix}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
