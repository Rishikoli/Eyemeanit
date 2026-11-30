"""Command line for the Adaption master class (eyemeanit/adaption_client.py).

Free (read-only or price checks):
  python scripts/adaption_cli.py check                         # key works? which models can we train?
  python scripts/adaption_cli.py datasets | runs               # what's on the account
  python scripts/adaption_cli.py status  DATASET_ID
  python scripts/adaption_cli.py upload  FILE [--name N] [--raw]
  python scripts/adaption_cli.py estimate DATASET_ID --similar-rows 2600
  python scripts/adaption_cli.py hyperparams DATASET_ID [--model M]
  python scripts/adaption_cli.py run EXPERIMENT_ID
  python scripts/adaption_cli.py ledger                        # every call + credits so far

Spend credits (each refuses without --yes unless the price is under --max-credits):
  python scripts/adaption_cli.py expand  DATASET_ID --similar-rows 2600 [--yes]
  python scripts/adaption_cli.py eval    DATASET_ID --name plausibility
  python scripts/adaption_cli.py train   DATASET_ID --name eyemeanit-main --yes
Afterwards:
  python scripts/adaption_cli.py download DATASET_ID OUT.jsonl
  python scripts/adaption_cli.py fetch-model EXPERIMENT_ID weights/eyemeanit-main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.adaption_client import DEFAULT_MODEL, FLIP_BLUEPRINT, LEDGER, Adaption, CreditGuard  # noqa: E402

PLAUSIBILITY_RUBRIC = (
    "You are checking training data for an AAC (augmentative communication) app. The prompt is a "
    "caregiver's line; the completion is the reply a user who types by eye gaze would give. Score 0-10: "
    "is the reply 2-7 words, plain everyday speech (English or natural Hinglish), a sensible answer to "
    "the caregiver's line, and something a real person would actually say? Penalise formal, wordy, "
    "robotic or off-topic replies."
)


def show(x) -> None:
    print(json.dumps(x, indent=2, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-credits", type=float, default=100.0, help="largest spend allowed without --yes")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check"); sub.add_parser("datasets"); sub.add_parser("runs"); sub.add_parser("ledger")
    p = sub.add_parser("status"); p.add_argument("dataset_id")
    p = sub.add_parser("run"); p.add_argument("experiment_id")
    p = sub.add_parser("upload"); p.add_argument("file"); p.add_argument("--name"); p.add_argument("--raw", action="store_true")
    for c in ("estimate", "expand"):
        p = sub.add_parser(c); p.add_argument("dataset_id"); p.add_argument("--similar-rows", type=int, required=True)
        p.add_argument("--no-rephrase", action="store_true"); p.add_argument("--yes", action="store_true")
        p.add_argument("--flip", action="store_true", help="v3 context-flip pair format (FLIP_BLUEPRINT, no length cap)")
        p.add_argument("--download", help="after expand: save the adapted rows to this JSONL")
    p = sub.add_parser("augment", help="retrieve matching rows (quote unless --domain-rows and --yes)")
    p.add_argument("dataset_id"); p.add_argument("--domain-rows", type=int); p.add_argument("--yes", action="store_true")
    p.add_argument("--download", help="wait, then save the new dataset to this JSONL")
    p = sub.add_parser("hyperparams"); p.add_argument("dataset_id"); p.add_argument("--model", default=DEFAULT_MODEL)
    p = sub.add_parser("eval"); p.add_argument("dataset_id"); p.add_argument("--name", default="plausibility")
    p.add_argument("--rubric", default=PLAUSIBILITY_RUBRIC)
    p = sub.add_parser("train"); p.add_argument("dataset_id"); p.add_argument("--name", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL); p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--lora-r", type=int); p.add_argument("--yes", action="store_true"); p.add_argument("--no-wait", action="store_true")
    p = sub.add_parser("download"); p.add_argument("dataset_id"); p.add_argument("out")
    p = sub.add_parser("fetch-model"); p.add_argument("experiment_id"); p.add_argument("out_dir")
    a = ap.parse_args()

    if a.cmd == "ledger":  # no API key needed
        rows = [json.loads(l) for l in LEDGER.read_text().splitlines()] if LEDGER.exists() else []
        for r in rows:
            print(r["time"], r["action"], {k: v for k, v in r.items() if k not in ("time", "action")})
        spent = sum(r.get("credits", 0) for r in rows if r["action"] == "expand")
        print(f"\nAdaptive Data credits spent (estimated): {spent:g}. AutoScientist costs: see the dashboard.")
        return

    ad = Adaption(max_credits=a.max_credits)
    try:
        if a.cmd == "check": show(ad.check())
        elif a.cmd == "datasets": show(ad.datasets())
        elif a.cmd == "runs": show(ad.runs())
        elif a.cmd == "status": show(ad.status(a.dataset_id))
        elif a.cmd == "run": show(ad.run(a.experiment_id))
        elif a.cmd == "upload": print(ad.upload(a.file, a.name, raw=a.raw))
        elif a.cmd in ("estimate", "expand"):
            style = {"blueprint": FLIP_BLUEPRINT, "length": None} if a.flip else {}
            if a.cmd == "estimate":
                print(f"~{ad.estimate_expand(a.dataset_id, a.similar_rows, rephrase=not a.no_rephrase, **style):g} credits")
            else:
                show(ad.expand(a.dataset_id, a.similar_rows, rephrase=not a.no_rephrase, yes=a.yes, **style))
                if a.download:
                    print(ad.download(a.dataset_id, a.download))
        elif a.cmd == "augment":
            if not a.domain_rows:
                print(ad.sdk.datasets.augment(a.dataset_id, domain_rows=500, estimate=True).model_dump())
            else:
                est = ad.sdk.datasets.augment(a.dataset_id, domain_rows=a.domain_rows, estimate=True).estimated_credits_consumed
                if est > ad.max_credits and not a.yes:
                    raise CreditGuard(f"this augment costs ~{est:g} credits (limit {ad.max_credits:g}); pass --yes")
                r = ad.sdk.datasets.augment(a.dataset_id, domain_rows=a.domain_rows,
                                            idempotency_key=f"augment-{a.dataset_id}-{a.domain_rows}").model_dump()
                nid = r.get("dataset_id")
                ad._log("augment", dataset_id=a.dataset_id, new_dataset_id=nid, domain_rows=a.domain_rows, credits=est)
                print("new dataset:", nid)
                if a.download and nid:
                    ad.wait_dataset(nid)
                    print(ad.download(nid, a.download))
        elif a.cmd == "hyperparams": show(ad.recommend_hyperparams(a.dataset_id, a.model))
        elif a.cmd == "eval": show(ad.custom_eval(a.dataset_id, a.rubric, a.name))
        elif a.cmd == "train":
            hp = {"lora_r": a.lora_r, "lora_alpha": 2 * a.lora_r} if a.lora_r else None
            eid = ad.train(a.dataset_id, a.name, model=a.model, max_iterations=a.iterations, hyperparams=hp, yes=a.yes)
            print("experiment:", eid)
            if not a.no_wait:
                show(ad.wait_training(eid))
        elif a.cmd == "download": print(ad.download(a.dataset_id, a.out))
        elif a.cmd == "fetch-model": print(ad.download_model(a.experiment_id, a.out_dir))
    except CreditGuard as e:
        sys.exit(f"stopped before spending credits: {e}")


if __name__ == "__main__":
    main()
