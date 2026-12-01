"""One wrapper around the official `adaption` SDK (pip install adaption==0.20.0).

Every step EyeMeanIt takes on the Adaption platform goes through this class, so that:
  - the API key comes from .env (never printed, never passed on the command line);
  - nothing that spends credits runs without a price check and an explicit yes;
  - every dataset id, experiment id and credit cost is appended to adaption_runs/ledger.jsonl,
    which is committed: it is the provenance record for the model card and for reproducing the runs.

How the platform is used (PLAN.md section 5 and 7):
  1. upload()        train seeds -> a dataset on Adaption
  2. expand()        Adaptive Data: rephrase + similar_rows -> *candidate* phrases (labels are ours)
  3. download()      candidates back to disk, for build_dataset.py to filter and label
  4. upload(raw=True) the final labelled train rows, trained on as-is
  5. train()         AutoScientist LoRA run (EyeMeanIt main, then the clean ablation)
  6. download_model() best LoRA checkpoint, scored with grade.py on Kaggle
  7. custom_eval()   rubric score on an *adapted* dataset (original vs adapted rows)

SDK facts checked against adaption 0.20.0 (Nov 27):
  - Adapt/expand return `estimated_credits_consumed`; expand costs 1 credit per 100 rows.
  - There is NO price quote for AutoScientist runs. get_preprocessing_credits is only for
    document (pdf/docx) datasets. So train() can't check a price; it needs yes=True.
  - "raw" mode is an upload option (processing_mode="raw" + column_mapping), not a train option.
  - Custom Evals score an adapted dataset, not a trained model.
"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "adaption_runs" / "ledger.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"

# brand_controls.blueprint: the system prompt for every generated completion. Without it, the pilot
# (Nov 28, dataset 51c3b235) answered each caregiver line as an expert assistant: median ~115 words,
# 0 of 671 rows usable as AAC replies. Examples here use no gate / context-flip / test phrase.
# v5: same AAC style, pushed harder for variety (v4 lost 1,498 generated replies as over-used repeats).
VARIETY = (" Every reply must be different from the others: never reuse a reply, vary the opening word, and cover "
           "requests, refusals, feelings, people, objects, places, times and corrections.")
AAC_BLUEPRINT_V5 = None  # set below, after AAC_BLUEPRINT
HINGLISH_BLUEPRINT = (
    "Write ONLY the reply of a person who cannot speak and types with their eyes on an AAC device, answering "
    "their caregiver in natural Hinglish (Hindi in Roman letters, with everyday English words where people "
    "really use them). Rules: first person; 2 to 7 words; all lowercase; no punctuation except an apostrophe; "
    "no digits. Use natural Hindi word order: 'paani do', 'pankha band karo', 'abhi mat karo', never 'karo "
    "paani'. Never explain or give advice. Vary the replies like a real person: requests, refusals ('nahi abhi "
    "nahi'), feelings ('thoda dard hai'), people ('beta ko bulao'), corrections ('thoda aur upar'), times "
    "('shaam ko'). Never reuse a reply; vary the first word; do not start most replies with 'haan'."
)

# v3: new training context-flip pairs, grown from our 45 hand-written TRAINING pairs (never dev or test).
# One row = one pair. Code keeps only real one-slip opposite pairs; labels are still computed, not generated.
FLIP_BLUEPRINT = (
    "Each row is one pair of opposite short replies that a person who types with their eyes on an AAC device "
    "might give, and two caregiver situations. Prompt: the two replies separated by ' / '. Completion: two "
    "short caregiver lines separated by ' / ': in the first, the FIRST reply is clearly the right one; in the "
    "second, the SECOND reply is clearly right. Rules: replies are 2 to 7 plain everyday words, all lowercase, "
    "no punctuation except an apostrophe, and differ only by an opposite word (on/off, start/stop, no/more, "
    "do/don't; in Hinglish karo/mat karo, haan/nahi, garam/thanda). Never use open/close. Caregiver "
    "lines are under 14 words, everyday care situations at home or in hospital, and must not contain the reply "
    "words themselves. Keep Hinglish pairs in natural Hinglish in Roman letters. Vary topics: comfort, food, "
    "devices, visitors, medicine, hygiene, outings, sleep, phone calls."
)

AAC_BLUEPRINT = (
    "Write ONLY the reply of a person who cannot speak and types with their eyes on an AAC device, "
    "answering their caregiver. Rules: first person; 2 to 7 words; plain everyday words; all lowercase; "
    "no punctuation except an apostrophe; no digits. Never explain, never give advice, never answer as an "
    "expert, doctor or assistant, never ask the caregiver a long question. If the caregiver line is in "
    "Hinglish (Hindi written in Roman letters), reply in natural Hinglish in Roman letters; otherwise reply "
    "in English. Vary the replies like a real person: often NOT a plain yes. Use refusals, corrections, "
    "requests for something different, and short instructions (stop it, turn it off, don't do that, a "
    "little more, no more, later please). Do not start replies with 'yes please'. Examples: 'Are you warm enough?' -> 'another blanket please'; 'Chai piyoge?' -> "
    "'haan thodi si'; 'Shall I open the curtains?' -> 'not yet thank you'; 'Where does it hurt?' -> "
    "'my lower back'."
)


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=value lines from .env into os.environ (existing env vars win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and k not in os.environ:
            os.environ[k] = v


class CreditGuard(RuntimeError):
    """Raised instead of spending credits without a price check or an explicit yes."""


class Adaption:
    def __init__(self, max_credits: float = 100.0, ledger: Path = LEDGER):
        load_env()
        if not os.environ.get("ADAPTION_API_KEY"):
            raise RuntimeError("ADAPTION_API_KEY is empty. Put it in .env (and save the file).")
        from adaption import Adaption as _SDK  # imported late so tests don't need the package

        self.sdk = _SDK()
        self.max_credits = max_credits  # largest single spend allowed without yes=True
        self.ledger = ledger

    # ---------------------------------------------------------------- bookkeeping
    def _log(self, action: str, **fields: Any) -> None:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        rec = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, **fields}
        with self.ledger.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    @staticmethod
    def _key(*parts: Any) -> str:
        """Stable idempotency key: retrying the same request never charges twice."""
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]

    # ---------------------------------------------------------------- read-only
    def check(self) -> dict:
        """Key works? Which base models can we train? Free."""
        models = self.sdk.autoscientist.list_models().models
        ids = [m.id for m in models]
        return {
            "models": ids,
            "qwen35_4b": next((m.model_dump() for m in models if m.id == DEFAULT_MODEL), None),
            "gemma3_4b": next((m.model_dump() for m in models if "gemma-3-4b" in m.id.lower()), None),
        }

    def status(self, dataset_id: str) -> dict:
        return self.sdk.datasets.get_status(dataset_id).model_dump()

    def datasets(self, limit: int = 20) -> list[dict]:
        page = self.sdk.datasets.list(limit=limit)
        return [d.model_dump() for _, d in zip(range(limit), page)]

    def runs(self, limit: int = 20) -> list[dict]:
        page = self.sdk.autoscientist.list(limit=limit)
        return [r.model_dump() for _, r in zip(range(limit), page)]

    def run(self, experiment_id: str) -> dict:
        return self.sdk.autoscientist.get(experiment_id).model_dump()

    def recommend_hyperparams(self, dataset_id: str, model: str = DEFAULT_MODEL) -> dict:
        return self.sdk.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=model).model_dump()

    # ---------------------------------------------------------------- datasets
    def upload(self, path: str | Path, name: str | None = None, raw: bool = False,
               prompt: str = "prompt", completion: str = "completion", wait: bool = True) -> str:
        """Upload a csv/jsonl. raw=True: train on the rows exactly as written (our labelled rows).
        Uploading is free; it is adapting/expanding/training that costs credits."""
        path = Path(path)
        kw: dict[str, Any] = {"name": name or path.stem}
        if raw:
            kw |= {"processing_mode": "raw", "column_mapping": {"prompt": prompt, "completion": completion}}
        res = self.sdk.datasets.upload_file(path, **kw)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self._log("upload", dataset_id=res.dataset_id, file=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                  sha256=sha, raw=raw, name=kw["name"])
        if wait:
            self.wait_dataset(res.dataset_id)
        return res.dataset_id

    def upload_preference(self, path: str | Path, name: str | None = None, wait: bool = True) -> str:
        """Raw preference upload: `prompt`, `chosen`, `rejected` columns (scripts/build_preference.py). Free."""
        path = Path(path)
        kw: dict[str, Any] = {"name": name or path.stem, "processing_mode": "raw",
                              "column_mapping": {"prompt": "prompt", "chosen": "chosen", "rejected": "rejected"}}
        res = self.sdk.datasets.upload_file(path, **kw)
        self._log("upload_preference", dataset_id=res.dataset_id, file=str(path), name=kw["name"],
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if wait:
            self.wait_dataset(res.dataset_id)
        return res.dataset_id

    def wait_dataset(self, dataset_id: str, timeout: float = 3600) -> dict:
        st = self.sdk.datasets.wait_for_completion(dataset_id, timeout=timeout)
        if st.status == "failed":
            raise RuntimeError(f"dataset {dataset_id} failed: {st.model_dump()}")
        return st.model_dump()

    def _adapt_kwargs(self, similar_rows: int, rephrase: bool, dedup: bool,
                      prompt: str, completion: str | None, context: list[str] | None,
                      blueprint: str | None = AAC_BLUEPRINT, length: str | None = "minimal") -> dict:
        cm: dict[str, Any] = {"prompt": prompt}
        if completion:
            cm["completion"] = completion
        if context:
            cm["context"] = context
        kw: dict[str, Any] = {
            "column_mapping": cm,
            "recipe_specification": {"recipes": {"prompt_rephrase": rephrase, "deduplication": dedup,
                                                 "reasoning_traces": False}},
            "training_type": "instruction_dataset",
        }
        if similar_rows:
            kw["expand"] = {"similar_rows": similar_rows}
        bc: dict[str, Any] = {}
        if blueprint:
            bc["blueprint"] = blueprint
        if length:
            bc["length"] = length
        if bc:
            kw["brand_controls"] = bc
        return kw

    def estimate_expand(self, dataset_id: str, similar_rows: int, rephrase: bool = True, dedup: bool = True,
                        prompt: str = "prompt", completion: str | None = "completion",
                        context: list[str] | None = None, blueprint: str | None = AAC_BLUEPRINT,
                        length: str | None = "minimal") -> float:
        """Price an Adaptive Data run without starting it. Free."""
        kw = self._adapt_kwargs(similar_rows, rephrase, dedup, prompt, completion, context, blueprint, length)
        res = self.sdk.datasets.adapt(dataset_id, estimate=True, **kw)
        credits = float(res.estimated_credits_consumed)
        self._log("estimate_expand", dataset_id=dataset_id, similar_rows=similar_rows, credits=credits,
                  minutes=res.estimated_minutes, rephrase=rephrase,
                  brand_controls=kw.get("brand_controls", {}).get("length"),
                  blueprint_sha=hashlib.sha256(kw.get("brand_controls", {}).get("blueprint", "").encode()).hexdigest()[:12])
        return credits

    def expand(self, dataset_id: str, similar_rows: int, rephrase: bool = True, dedup: bool = True,
               prompt: str = "prompt", completion: str | None = "completion",
               context: list[str] | None = None, yes: bool = False, wait: bool = True,
               blueprint: str | None = AAC_BLUEPRINT, length: str | None = "minimal") -> dict:
        """Adaptive Data: rephrase our rows and add `similar_rows` new ones in their style.
        Prices it first; refuses above max_credits unless yes=True."""
        credits = self.estimate_expand(dataset_id, similar_rows, rephrase, dedup, prompt, completion, context,
                                       blueprint, length)
        if credits > self.max_credits and not yes:
            raise CreditGuard(f"this run costs ~{credits:g} credits (limit {self.max_credits:g}); pass yes=True")
        kw = self._adapt_kwargs(similar_rows, rephrase, dedup, prompt, completion, context, blueprint, length)
        kw["job_specification"] = {"idempotency_key": self._key("adapt", dataset_id, kw)}
        res = self.sdk.datasets.adapt(dataset_id, **kw)
        self._log("expand", dataset_id=dataset_id, similar_rows=similar_rows, credits=credits,
                  run_id=getattr(res, "run_id", None))
        if wait:
            return self.wait_dataset(dataset_id)
        return res.model_dump()

    def download(self, dataset_id: str, out: str | Path, fmt: str = "jsonl") -> Path:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.sdk.datasets.download(dataset_id, file_format=fmt).write_to_file(out)
        self._log("download", dataset_id=dataset_id, file=str(out), sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        return out

    def custom_eval(self, dataset_id: str, judge_prompt: str, name: str, wait: bool = True,
                    timeout: float = 3600) -> dict:
        """Rubric score of an adapted dataset (original vs adapted rows): score_before/after."""
        ev = self.sdk.datasets.custom_evals.create(dataset_id, judge_prompt=judge_prompt, name=name)
        t0 = time.time()
        while wait and ev.status not in ("succeeded", "failed") and time.time() - t0 < timeout:
            time.sleep(15)
            ev = self.sdk.datasets.custom_evals.get(ev.custom_eval_id, dataset_id=dataset_id)
        d = ev.model_dump()
        self._log("custom_eval", dataset_id=dataset_id, name=name, custom_eval_id=d["custom_eval_id"],
                  status=d["status"], score_before=d.get("score_before"), score_after=d.get("score_after"))
        return d

    # ---------------------------------------------------------------- training
    def train(self, dataset_id: str, name: str, model: str = DEFAULT_MODEL, max_iterations: int = 3,
              target_win_rate: float | None = None, hyperparams: dict | None = None,
              prompt: str = "original_prompt", completion: str = "original_completion",
              yes: bool = False, training_method: str = "instruction",
              chosen: str | None = None, rejected: str | None = None) -> str:
        """Start an AutoScientist LoRA run. A raw upload stores our `prompt`/`completion` columns as
        `original_prompt`/`original_completion` (checked Nov 29 by downloading it), hence the defaults. No augmentation (augmentation_* left at 0), since
        platform-generated rows would carry no labels. The API gives no price quote, so yes=True
        is always required. `name` (e.g. "eyemeanit-main", "ablation-clean") makes retries safe."""
        if not yes:
            raise CreditGuard("AutoScientist has no price quote in the API. Check the credit balance in the "
                              "dashboard, then call again with yes=True.")
        mapping: dict[str, Any] = {"prompt": prompt}
        if training_method == "alignment":  # preference pairs: supervised on chosen, then preference
            mapping |= {"chosen": chosen, "rejected": rejected}
        else:
            mapping["completion"] = completion
        kw: dict[str, Any] = {
            "dataset_id": dataset_id, "model": model, "training_method": training_method,
            "column_mapping": mapping,
            "max_iterations": max_iterations, "idempotency_key": self._key("train", dataset_id, name, model),
        }
        if target_win_rate is not None:
            kw["target_win_rate"] = target_win_rate
        if hyperparams:
            kw["hyperparams"] = hyperparams
        r = self.sdk.autoscientist.create(**kw)
        self._log("train", name=name, experiment_id=r.id, dataset_id=dataset_id, model=r.model,
                  max_iterations=r.max_iterations, target_win_rate=r.target_win_rate)
        return r.id

    def wait_training(self, experiment_id: str, timeout: float = 6 * 3600) -> dict:
        r = self.sdk.autoscientist.wait_for_completion(experiment_id, timeout=timeout).model_dump()
        self._log("train_done", experiment_id=experiment_id, status=r["status"], best_win_rate=r.get("best_win_rate"),
                  iterations=r.get("iterations_completed"), best_hyperparams=r.get("best_hyperparams"),
                  error=r.get("error"))
        return r

    def download_model(self, experiment_id: str, out_dir: str | Path) -> Path:
        """Best LoRA checkpoint (tar.gz) -> out_dir/ (adapter_config.json, adapter_model.safetensors, ...)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tgz = out_dir / f"{experiment_id}.tar.gz"
        self.sdk.autoscientist.download(experiment_id).write_to_file(tgz)
        with tarfile.open(tgz) as tf:
            tf.extractall(out_dir, filter="data")  # "data" filter blocks path tricks in the archive
        self._log("download_model", experiment_id=experiment_id, dir=str(out_dir),
                  sha256=hashlib.sha256(tgz.read_bytes()).hexdigest())
        return out_dir

AAC_BLUEPRINT_V5 = AAC_BLUEPRINT + VARIETY
