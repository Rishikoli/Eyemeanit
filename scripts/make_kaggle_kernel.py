"""Pack the repo code + eval data into a single private Kaggle GPU script and write its metadata.

Base Qwen (from HF):
  python scripts/make_kaggle_kernel.py --user <kaggle-username> --tag base4b \
      --evals gate=data/gate/gate.jsonl,flip=data/gate/context_flip.jsonl
Base Gemma 3 4B IT (attached from Kaggle Models, so no HF token goes into the script):
  python scripts/make_kaggle_kernel.py --user <kaggle-username> --slug eyemeanit-gemma3-baseline \
      --tag gemma3_4b_it --kaggle-model google/gemma-3/transformers/gemma-3-4b-it/1 \
      --evals gate=data/gate/gate.jsonl,flip=data/gate/context_flip.jsonl --out-dir kaggle/gemma3_kernel
Then:
  kaggle kernels push -p kaggle/<dir>
  kaggle kernels status <user>/<slug>
  kaggle kernels output <user>/<slug> -p results/kaggle_<tag>
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["eyemeanit", "scripts", "data"]

RUNNER = r'''
import base64, io, os, subprocess, tarfile
import glob
PAYLOAD = "__PAYLOAD__"
MODEL = "__MODEL__"
RUNS = __RUNS__  # [(tag, extra run_baseline.py args)], run in order
EVALS = __EVALS__
MODES = __MODES__
KAGGLE_MODEL = "__KAGGLE_MODEL__"
if MODEL == "KAGGLE_INPUT":  # a model attached through model_sources: find its folder
    hits = [d for root in ("/kaggle/input", "/kaggle/input-models")
            for d, _, files in os.walk(root, followlinks=True) if "config.json" in files]
    print("model folders under /kaggle/input:", hits, flush=True)
    if not hits:  # not mounted: download with the kernel's own Kaggle login (needs the licence accepted)
        import kagglehub
        handle = KAGGLE_MODEL.rsplit("/", 1)[0] if KAGGLE_MODEL.count("/") == 4 else KAGGLE_MODEL
        path = kagglehub.model_download(handle)
        hits = [d for d, _, files in os.walk(path, followlinks=True) if "config.json" in files]
        print("kagglehub:", path, hits, flush=True)
    MODEL = sorted(hits, key=len)[0]
os.makedirs("/kaggle/working/eyemeanit", exist_ok=True)
os.chdir("/kaggle/working/eyemeanit")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz").extractall(".", filter="data")

def sh(cmd):
    print("\n$ " + cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip install -q -U transformers accelerate peft")
for TAG, EXTRA in RUNS:
    for name, path in EVALS:
        for mode in MODES:
            flag = "--unspaced" if mode == "unspaced" else ""
            out = f"results/{name}_{TAG}_{mode}.jsonl"
            sh(f"python scripts/run_baseline.py --rows {path} --model {MODEL} {flag} {EXTRA} --out {out}")
            sh(f"python -m eyemeanit.grade --rows {path} --preds {out}")
'''


def make_payload() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in INCLUDE:
            tar.add(ROOT / name, arcname=name,
                    filter=lambda t: None if "__pycache__" in t.name else t)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", default="eyemeanit-gate-baseline")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--evals", default="gate=data/gate/gate.jsonl", help="name=path,name=path")
    ap.add_argument("--modes", default="spaced", help="spaced,unspaced")
    ap.add_argument("--tag", default="base4b", help="model tag in the output file names")
    ap.add_argument("--kaggle-model", default=None,
                    help="Kaggle Models handle owner/model/framework/variation/version; used instead of --model")
    ap.add_argument("--extra", default="", help="extra run_baseline.py args, e.g. '--prompt tuned'")
    ap.add_argument("--runs", default=None,
                    help="several configs in one kernel: 'tag=extra args;tag=extra args' (overrides --tag/--extra)")
    ap.add_argument("--out-dir", default=str(ROOT / "kaggle/gate_kernel"))
    args = ap.parse_args()

    evals = [tuple(e.split("=", 1)) for e in args.evals.split(",")]
    for _, path in evals:
        if not (ROOT / path).exists():
            raise SystemExit(f"missing eval file: {path}")
    modes = args.modes.split(",")
    runs = ([tuple(x.strip().split("=", 1)) for x in args.runs.split(";") if x.strip()] if args.runs
            else [(args.tag, args.extra)])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = "KAGGLE_INPUT" if args.kaggle_model else args.model
    script = (RUNNER.replace("__PAYLOAD__", make_payload()).replace("__MODEL__", model)
              .replace("__RUNS__", repr(runs)).replace("__KAGGLE_MODEL__", args.kaggle_model or "")
              .replace("__EVALS__", repr(evals)).replace("__MODES__", repr(modes)))
    (out / "run_gate.py").write_text(script)
    meta = {
        "id": f"{args.user}/{args.slug}", "title": args.slug, "code_file": "run_gate.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [args.kaggle_model] if args.kaggle_model else [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}/run_gate.py ({(out / 'run_gate.py').stat().st_size // 1024} KB): "
          f"model={args.kaggle_model or args.model} runs={runs} evals={evals} modes={modes}")


if __name__ == "__main__":
    main()
