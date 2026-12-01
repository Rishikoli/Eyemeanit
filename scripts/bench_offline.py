"""Offline speed test: run a GGUF model on this computer's CPU with llama.cpp and time every answer.

  python scripts/bench_offline.py --gguf weights/Qwen3.5-4B-Q4_K_M.gguf --prompt tuned --limit 30
  python scripts/bench_offline.py --gguf weights/Qwen3.5-4B-Q4_K_M.gguf --prompt fewshot   # also gradeable

Starts llama-server (tools/llama-*/llama-server), sends the same prompts as run_baseline.py, and saves one
record per row (raw answer, parsed answer, wall seconds, llama.cpp timings) to results/offline/. Prints:
time until the 3 suggestions appear (p50/p95), prompt and generation speed, peak RAM, file size.
The system prompt is identical for every row, so llama.cpp reuses it from its cache, as the app would.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.grade import grade_files, load_jsonl, parse_prediction  # noqa: E402
from eyemeanit.prompt import build_messages, build_tuned_messages, qwen_chat, shared_prefix, tuned_version  # noqa: E402


def server_bin() -> Path:
    hits = sorted(ROOT.glob("tools/llama-*/llama-server"))
    if not hits:
        raise SystemExit("llama-server not found under tools/; download a llama.cpp release there first")
    return hits[-1]


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def peak_rss_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--rows", default=str(ROOT / "data/gate/gate.jsonl"))
    ap.add_argument("--prompt", choices=["tuned", "tuned_v2", "fewshot"], default="tuned",
                    help="tuned = the short prompt the fine-tuned model uses; fewshot = the base-model prompt")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--server-args", default="", help="extra llama-server flags, e.g. \"-ctxcp 8 -cms 32\"")
    args = ap.parse_args()

    gguf = Path(args.gguf)
    tag = args.tag or f"{gguf.stem}_{args.prompt}"
    out = ROOT / f"results/offline/{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(server_bin()), "-m", str(gguf), "--port", str(args.port), "-c", "4096", "--no-webui",
           "-ctxcp", "16", "-cms", "1"] + args.server_args.split()
    if args.threads:
        cmd += ["-t", str(args.threads)]
    env = {**os.environ, "LD_LIBRARY_PATH": str(server_bin().parent)}
    log = open(out.with_suffix(".server.log"), "w")
    t_load = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{args.port}"
    try:
        while True:
            if proc.poll() is not None:
                raise SystemExit(f"llama-server exited; see {out.with_suffix('.server.log')}")
            try:
                if json.loads(urllib.request.urlopen(base + "/health", timeout=2).read()).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        load_s = time.time() - t_load
        rows = load_jsonl(args.rows)[: args.limit]

        def render(row: dict) -> str:
            v = tuned_version(args.prompt)
            return qwen_chat(build_tuned_messages(row, v) if v else build_messages(row))

        # Warm up on the instructions only: two made-up rows that differ from the first caregiver line on (as
        # demo/server.py does). Using two real rows put their shared caregiver line into the prefix, so the cache
        # broke at the first row with a different line and every later row re-read all ~230 tokens (Dec 2).
        prefix = shared_prefix(render({"context": ["a"], "typed": "ab", "lang": "en"}),
                               render({"context": ["b"], "typed": "cd", "lang": "hinglish"}))
        t_w = time.time()
        warm = post(base + "/completion", {"prompt": prefix, "n_predict": 1, "cache_prompt": True})
        warmup = {"prefix_tokens": warm["timings"]["prompt_n"], "seconds": round(time.time() - t_w, 1)}
        recs = []
        with out.open("w", encoding="utf-8") as f:
            for i, row in enumerate(rows, 1):
                t0 = time.time()
                r = post(base + "/completion", {"prompt": render(row), "n_predict": 160, "temperature": 0,
                                                 "cache_prompt": True})
                wall = time.time() - t0
                raw = r["content"]
                tm = r.get("timings", {})
                rec = {"id": row["id"], "raw": raw, "parsed": parse_prediction(raw), "seconds": wall,
                       "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                       "gen_tokens": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms")}
                recs.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 10 == 0:
                    print(f"{i}/{len(rows)}  median {statistics.median(x['seconds'] for x in recs):.2f}s", flush=True)
        rss = peak_rss_mb(proc.pid)
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    warm = recs[1:] if len(recs) > 1 else recs
    secs = [r["seconds"] for r in warm]
    gen_tps = [1000 * r["gen_tokens"] / r["predicted_ms"] for r in warm if r.get("predicted_ms")]
    pp = [r["prompt_n"] for r in warm if r.get("prompt_n") is not None]
    pp_tps = [1000 * r["prompt_n"] / r["prompt_ms"] for r in warm if r.get("prompt_ms") and r["prompt_n"]]
    summary = {
        "gguf": gguf.name, "file_gb": round(gguf.stat().st_size / 1e9, 2), "prompt": args.prompt, "rows": len(recs),
        "cpu": open("/proc/cpuinfo").read().split("model name")[1].split(":")[1].split("\n")[0].strip(),
        "threads": args.threads or "default", "load_seconds": round(load_s, 1), "warmup": warmup,
        "first_answer_seconds": round(recs[0]["seconds"], 2),
        "answer_seconds_p50": round(statistics.median(secs), 2), "answer_seconds_p95": round(pct(secs, 0.95), 2),
        "new_prompt_tokens_p50": statistics.median(pp) if pp else None,
        "prompt_tokens_per_s": round(statistics.median(pp_tps), 1) if pp_tps else None,
        "gen_tokens_p50": statistics.median(r["gen_tokens"] for r in warm),
        "gen_tokens_per_s": round(statistics.median(gen_tps), 1) if gen_tps else None,
        "peak_ram_gb": round(rss / 1024, 2) if rss else None,
        "json_valid": round(sum(r["parsed"] is not None for r in recs) / len(recs), 3),
    }
    if args.limit is None and Path(args.rows).name == "gate.jsonl":
        s, _ = grade_files(args.rows, str(out))
        summary["gate_top3"] = s["top3"]
        summary["gate_flag_f1"] = s["flag_f1"]
    (out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
