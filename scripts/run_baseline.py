"""Run a model on a JSONL eval set and save raw predictions. The same script runs every row of the
results table (base few-shot baselines AND the fine-tuned models), so the comparison is fair.

Prompts
  --prompt fewshot   base models: system + 5 fixed examples (eyemeanit/prompt.py build_messages)
  --prompt tuned     fine-tuned models: the exact training prompt (prompt.py tuned_prompt), no examples
  Gemma has no system role: the system text is folded into the first user turn (--fold-system,
  automatic when the model path contains "gemma").

Backends
  hf      transformers on a GPU (Kaggle / Colab). Needs: pip install -U transformers accelerate torch
  ollama  local Ollama server (native /api/chat, with think=false)
  openai  any OpenAI-compatible server (vLLM, llama-server); sends enable_thinking=false

Examples
  python scripts/run_baseline.py --backend hf --model Qwen/Qwen3.5-4B --limit 3      # smoke test first
  python scripts/run_baseline.py --backend hf --model Qwen/Qwen3.5-4B --out results/base4b_spaced.jsonl
  python scripts/run_baseline.py --backend hf --model Qwen/Qwen3.5-4B --unspaced --out results/base4b_unspaced.jsonl
  python scripts/run_baseline.py --backend hf --model google/gemma-3-4b-it --out results/gate_gemma3_4b_it.jsonl
  python scripts/run_baseline.py --backend hf --model Qwen/Qwen3.5-4B --adapter eyemeanit-lora --prompt tuned \
      --out results/gate_eyemeanit.jsonl
  python -m eyemeanit.grade --rows data/gate/gate.jsonl --preds results/base4b_spaced.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.grade import load_jsonl, parse_prediction  # noqa: E402
from eyemeanit.prompt import (build_ladder_messages, build_messages, build_tuned_messages,  # noqa: E402
                              fold_system, load_pool, tuned_version)


_FLAG_KEY = re.compile(r'"safety_ambiguous"\s*:\s*$')


def flag_step(pieces: list[str]) -> int | None:
    """Index of the generated token that holds the safety_ambiguous value (true/false), or None.

    `pieces` are the generated tokens decoded one by one. Used for the caution curve (PLAN.md section 6, "Caution curve").
    """
    text = ""
    for k, piece in enumerate(pieces):
        if piece.strip() and _FLAG_KEY.search(text):
            return k if piece.strip()[0] in "tfTF" else None
        text += piece
    return None


class HFBackend:
    def __init__(self, model_id: str, max_new_tokens: int, adapter: str | None = None,
                 samples: int = 0, temperature: float = 0.8, thinking: bool = False):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(adapter or model_id)
        self.templater = self.tok
        if not getattr(self.tok, "chat_template", None):
            from transformers import AutoProcessor
            self.templater = AutoProcessor.from_pretrained(model_id)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        # Qwen3.5 checkpoints are multimodal (Qwen3_5ForConditionalGeneration); try loaders in order.
        import transformers
        self.model, errors = None, []
        for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
            cls = getattr(transformers, name, None)
            if cls is None:
                continue
            try:
                self.model = cls.from_pretrained(model_id, dtype=dtype, device_map="auto")
                print(f"loaded {model_id} with {name} ({dtype})", file=sys.stderr)
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {e}")
        if self.model is None:
            raise RuntimeError("could not load model:\n" + "\n".join(errors))
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
            print(f"merged LoRA adapter {adapter}", file=sys.stderr)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.samples, self.temperature, self.last_samples = samples, temperature, []
        self.thinking = thinking
        self.last_seconds, self.last_tokens = None, None
        first = lambda v: self.tok.encode(v, add_special_tokens=False)[0]  # noqa: E731
        self.true_ids = sorted({first(v) for v in ("true", " true", "True", " True")})
        self.false_ids = sorted({first(v) for v in ("false", " false", "False", " False")})

    def __call__(self, messages: list[dict]) -> tuple[str, float | None]:
        try:
            text = self.templater.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=self.thinking)
        except TypeError:
            text = self.templater.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if not getattr(self, "_shown", False):
            print("=== first rendered prompt ===\n" + text + "\n=== end ===", file=sys.stderr)
            self._shown = True
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        t0 = time.time()
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      return_dict_in_generate=True, output_scores=True)
        gen = out.sequences[0][ids["input_ids"].shape[1]:]
        self.last_seconds, self.last_tokens = time.time() - t0, len(gen)
        raw = self.tok.decode(gen, skip_special_tokens=False if self.thinking else True)
        # Probability of `true` vs `false` at the flag token: the caution curve's input.
        p_flag = None
        pieces = [self.tok.decode([t]) for t in gen.tolist()]
        start = 0
        if self.thinking:  # only look for the flag in the answer, after the reasoning
            text = ""
            for i, piece in enumerate(pieces):
                text += piece
                if "</think>" in text:
                    start = i + 1
                    break
            raw = raw.split("</think>")[-1]
            for special in (self.tok.eos_token or "", "<|im_end|>", "<|endoftext|>"):
                raw = raw.replace(special, "") if special else raw
        k = flag_step(pieces[start:])
        k = None if k is None else k + start
        if k is not None and k < len(out.scores):
            probs = self.torch.softmax(out.scores[k][0].float(), dim=-1)
            pt, pf = probs[self.true_ids].sum().item(), probs[self.false_ids].sum().item()
            p_flag = pt / (pt + pf) if pt + pf > 0 else None
        # Extra sampled answers for the keyboard reranker (PLAN.md section 6, row S1). The greedy answer is unchanged.
        self.last_samples = []
        if self.samples:
            with self.torch.no_grad():
                s = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=True,
                                        temperature=self.temperature, top_p=0.95,
                                        num_return_sequences=self.samples)
            self.last_samples = [self.tok.decode(x[ids["input_ids"].shape[1]:], skip_special_tokens=True)
                                 for x in s]
        return raw, p_flag


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


class OllamaBackend:
    def __init__(self, model: str, base_url: str, max_new_tokens: int):
        self.model, self.url, self.n = model, base_url.rstrip("/") + "/api/chat", max_new_tokens

    def __call__(self, messages: list[dict]) -> tuple[str, None]:
        r = _post(self.url, {"model": self.model, "messages": messages, "stream": False, "think": False,
                             "options": {"temperature": 0, "num_predict": self.n}})
        return r["message"]["content"], None


class OpenAIBackend:
    def __init__(self, model: str, base_url: str, max_new_tokens: int):
        self.model, self.url, self.n = model, base_url.rstrip("/") + "/chat/completions", max_new_tokens

    def __call__(self, messages: list[dict]) -> tuple[str, None]:
        r = _post(self.url, {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.n,
                             "chat_template_kwargs": {"enable_thinking": False}})
        return r["choices"][0]["message"]["content"], None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "data/gate/gate.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/base_spaced.jsonl"))
    ap.add_argument("--backend", choices=["hf", "ollama", "openai"], default="hf")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--unspaced", action="store_true", help="show typed letters as 'mwp' instead of 'm w p'")
    ap.add_argument("--no-fewshot", action="store_true")
    ap.add_argument("--prompt", choices=["fewshot", "tuned", "tuned_v2", "zeroshot", "nshot", "keyboard", "retrieval", "best"],
                    default="fewshot", help="see PLAN.md section 6, Prompting ladder")
    ap.add_argument("--shots", type=int, default=5, help="examples for nshot / retrieval / best")
    ap.add_argument("--pool", default=str(ROOT / "data/prompt_pool/pool.jsonl"),
                    help="example pool for nshot > 5 / retrieval / best (train templates only)")
    ap.add_argument("--thinking", action="store_true", help="hf only: let the model reason before answering")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (hf backend); merged before eval")
    ap.add_argument("--fold-system", action="store_true", help="put system text in the first user turn")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--samples", type=int, default=0,
                    help="hf only: also save N sampled answers per row, for scripts/rerank.py (PLAN.md section 6, row S1)")
    ap.add_argument("--temperature", type=float, default=0.8)
    args = ap.parse_args()

    if args.thinking and args.max_new_tokens == 160:
        args.max_new_tokens = 1536  # room for the reasoning; a run that never closes </think> counts as invalid
    if args.backend == "hf":
        gen = HFBackend(args.model, args.max_new_tokens, args.adapter, args.samples, args.temperature,
                        args.thinking)
    elif args.backend == "ollama":
        gen = OllamaBackend(args.model, args.base_url, args.max_new_tokens)
    else:
        gen = OpenAIBackend(args.model, args.base_url, args.max_new_tokens)

    fold = args.fold_system or "gemma" in args.model.lower()
    if args.prompt.startswith("tuned") and args.unspaced:
        raise SystemExit("--prompt tuned always uses spaced input (that is what training used)")

    pool = load_pool(args.pool) if args.prompt in ("nshot", "retrieval", "best") and Path(args.pool).exists() else None

    def messages(row: dict) -> list[dict]:
        if args.prompt.startswith("tuned"):
            return build_tuned_messages(row, tuned_version(args.prompt))
        if args.prompt != "fewshot":
            msgs = build_ladder_messages(row, args.prompt, args.shots, pool, spaced_input=not args.unspaced)
            return fold_system(msgs) if fold else msgs
        msgs = build_messages(row, spaced_input=not args.unspaced, fewshot=not args.no_fewshot)
        return fold_system(msgs) if fold else msgs

    rows = load_jsonl(args.rows)[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {p["id"] for p in load_jsonl(str(out))} if out.exists() else set()
    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            if row["id"] in done:
                continue
            raw, p_flag = gen(messages(row))
            parsed = parse_prediction(raw)
            rec = {"id": row["id"], "raw": raw, "parsed": parsed, "p_flag": p_flag,
                   "seconds": getattr(gen, "last_seconds", None), "gen_tokens": getattr(gen, "last_tokens", None)}
            if getattr(gen, "last_samples", None):
                rec["samples"] = gen.last_samples
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if args.limit and args.limit <= 5:
                print(f"--- {row['id']}  typed={row['typed']}  target={row['target']!r}\n{raw}\n")
            elif i % 10 == 0:
                print(f"{i}/{len(rows)}  {time.time() - t0:.0f}s")
    print(f"saved predictions to {out}")


if __name__ == "__main__":
    main()
