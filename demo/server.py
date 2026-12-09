"""EyeMeanIt demo server: serves the gaze keyboard page and decodes typed letters with a local model.

UI only, no model (nearest gate phrase by slip distance, just to build and test the page):
  python demo/server.py --mock

With a real model through llama.cpp (offline):
  llama-server -m weights/Qwen3.5-4B-Q4_K_M.gguf --lora weights/eyemeanit-main-v4-lora-f16.gguf --port 8081 -c 4096 -ctxcp 16 -cms 1
  python demo/server.py --llm-url http://127.0.0.1:8081 --prompt tuned_v2  # fine-tuned EyeMeanIt (v4, the final model)
  python demo/server.py --llm-url http://127.0.0.1:8081 --prompt fewshot   # base model, 5-shot

Then open http://127.0.0.1:8000 in Chrome or Firefox and allow the webcam for gaze mode.
Listen (the caregiver speaks instead of typing their line): pip install faster-whisper, and ffmpeg; offline, English.

The prompt comes from eyemeanit/prompt.py, the same code the baselines and the training rows use.
Collect mode appends one row per typed phrase to data/real_gaze/sessions.jsonl (the real-gaze test set).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import re
import subprocess
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyemeanit.abbreviate import abbreviate, normalize  # noqa: E402
from eyemeanit.grade import letter_check, load_jsonl, parse_prediction  # noqa: E402
from eyemeanit.keyboard import INF, slip_distance  # noqa: E402
from eyemeanit.personal import clean_phrases, merge as merge_personal  # noqa: E402
from eyemeanit.prompt import ask_from, build_messages, build_tuned_messages, qwen_chat, shared_prefix, tuned_version  # noqa: E402

DEMO = ROOT / "demo"
PROMPTS = ROOT / "data/real_gaze/prompts.json"
SESSIONS = ROOT / "data/real_gaze/sessions.jsonl"
PERSONAL = ROOT / "data/personal/phrases.json"  # the user's own phrases; stays on this computer
GAZE_CHECKS = ROOT / "data/personal/gaze_checks.jsonl"  # gaze-test coordinates only (no video); stays here
LANGS = {"en", "hinglish"}
MAX_TYPED = 20
MAX_BODY = 200_000
MAX_AUDIO = 4_000_000  # about a minute of browser audio; a caregiver's line is a few seconds


# ---------- input cleaning ----------

def clean_typed(s) -> str:
    return "".join(c for c in str(s or "").lower() if "a" <= c <= "z")[:MAX_TYPED]


def clean_context(ctx) -> list[str]:
    if isinstance(ctx, str):
        ctx = [ctx]
    if not isinstance(ctx, list):
        return []
    return [str(t).strip()[:300] for t in ctx if str(t).strip()][-3:]


def clean_lang(lang) -> str:
    return lang if lang in LANGS else "en"


# ---------- decoders ----------

class MockDecoder:
    """No model. Returns the nearest gate / context-flip phrases by keyboard slip distance.

    Only for building the page. It ignores the context, so it is NOT a baseline.
    """

    name = "mock (no model)"

    def __init__(self) -> None:
        self.rows = []
        for p in ("data/gate/gate.jsonl", "data/gate/context_flip.jsonl"):
            if (ROOT / p).exists():
                self.rows += load_jsonl(str(ROOT / p))

    def decode(self, context: list[str], typed: str, lang: str) -> tuple[dict | None, str | None]:
        scored = sorted(((slip_distance(r["clean"], typed), r["lang"] != lang, i) for i, r in enumerate(self.rows)))
        seen, picks = set(), []
        for d, _, i in scored:
            if d == INF:
                break
            r = self.rows[i]
            if normalize(r["target"]) not in seen:
                seen.add(normalize(r["target"]))
                picks.append(r)
            if len(picks) == 3:
                break
        if not picks:
            return {"candidates": ["(mock) no close phrase"], "safety_ambiguous": False, "ask": None}, None
        top = picks[0]
        if top.get("safety_ambiguous") and top.get("partner"):
            rest = [p["target"] for p in picks[1:] if normalize(p["target"]) != normalize(top["partner"])]
            cands = [top["target"], top["partner"]] + rest[:1]
            return {"candidates": cands, "safety_ambiguous": True,
                    "ask": f"{top['target'].capitalize()}, or {top['partner']}?"}, None
        return {"candidates": [p["target"] for p in picks], "safety_ambiguous": False, "ask": None}, None


class LlamaCppDecoder:
    """llama.cpp llama-server through raw /completion, Qwen chat template, thinking off. Greedy.

    Qwen3.5 can't reuse a cached prompt prefix unless it was stored as a checkpoint, so start
    llama-server with `-ctxcp 16 -cms 1`. At start-up we send the fixed instructions once
    (n_predict 1); each message then reads only its own ~33 new tokens instead of ~230.
    """

    def __init__(self, url: str, prompt: str) -> None:
        self.url = url.rstrip("/") + "/completion"
        self.prompt = prompt
        self.name = f"llama.cpp ({prompt} prompt, warmed)"
        a = self._render({"context": ["a"], "typed": "ab", "lang": "en"})
        b = self._render({"context": ["b"], "typed": "cd", "lang": "hinglish"})
        try:
            self._post({"prompt": shared_prefix(a, b), "n_predict": 1, "cache_prompt": True})
        except (urllib.error.URLError, OSError) as e:
            print(f"warm-up skipped, llama-server not reachable yet: {e}", file=sys.stderr)

    def _render(self, row: dict) -> str:
        v = tuned_version(self.prompt)
        return qwen_chat(build_tuned_messages(row, v) if v else build_messages(row))

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)

    def decode(self, context: list[str], typed: str, lang: str) -> tuple[dict | None, str | None]:
        row = {"context": context, "typed": typed, "lang": lang}
        raw = self._post({"prompt": self._render(row), "n_predict": 160, "temperature": 0,
                          "cache_prompt": True})["content"]
        return letter_check(parse_prediction(raw), typed), raw  # flag kept only if both options fit the letters


class LlamaDecoder:
    """Any OpenAI-compatible chat endpoint (llama.cpp llama-server, vLLM). Greedy, thinking off."""

    def __init__(self, url: str, prompt: str, model: str | None) -> None:
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.prompt = prompt
        self.model = model
        self.name = f"{model or 'local model'} ({prompt} prompt)"

    def decode(self, context: list[str], typed: str, lang: str) -> tuple[dict | None, str | None]:
        row = {"context": context, "typed": typed, "lang": lang}
        v = tuned_version(self.prompt)
        msgs = build_tuned_messages(row, v) if v else build_messages(row)
        body = {"messages": msgs, "temperature": 0, "max_tokens": 256,
                "chat_template_kwargs": {"enable_thinking": False}}
        if self.model:
            body["model"] = self.model
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = json.load(r)["choices"][0]["message"]["content"]
        return letter_check(parse_prediction(raw), typed), raw  # flag kept only if both options fit the letters


# ---------- personal phrases ----------

def load_personal() -> list[dict]:
    try:
        return clean_phrases(json.loads(PERSONAL.read_text(encoding="utf-8")).get("phrases", []))
    except (OSError, json.JSONDecodeError):
        return []


def save_personal(items) -> list[dict]:
    phrases = clean_phrases(items)
    PERSONAL.parent.mkdir(parents=True, exist_ok=True)
    PERSONAL.write_text(json.dumps({"phrases": phrases}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return phrases


# ---------- collect mode ----------

def load_prompts() -> list[dict]:
    if not PROMPTS.exists():
        return []
    return json.loads(PROMPTS.read_text(encoding="utf-8")).get("prompts", [])


_PARTICIPANT = re.compile(r"^[A-Z0-9]{1,8}$")


def clean_participant(v) -> str:
    """Pseudonymous volunteer code (P01, P02, ...): no names, so a person can be withdrawn by code."""
    code = str(v or "").strip().upper()
    if not _PARTICIPANT.match(code):
        raise ValueError("participant code must be 1-8 letters/digits, e.g. P01")
    return code


def make_record(body: dict) -> dict:
    """One real-gaze row, in the same shape as the gate rows so grade.py can score it.

    safety_ambiguous / partner are filled later by the dataset builder (ambiguity.py), not here.
    """
    participant = clean_participant(body.get("participant"))
    if body.get("consent") is not True:
        raise ValueError("the volunteer has not agreed to the consent note")
    target = str(body.get("target", "")).strip()
    clean = abbreviate(target)
    prompt_id = str(body.get("prompt_id", ""))[:40]
    typed = clean_typed(body.get("typed"))
    d = slip_distance(clean, typed) if typed else INF
    keys = body.get("keys") if isinstance(body.get("keys"), list) else []
    return {
        "id": f"{participant}_{prompt_id}",
        "prompt_id": prompt_id,
        "participant": participant,
        "kind": "real_gaze",
        "lang": clean_lang(body.get("lang")),
        "context": clean_context(body.get("context")),
        "target": target,
        "aliases": [],
        "clean": clean,
        "typed": typed,
        "slips": None if d == INF else d,
        "input_mode": str(body.get("input_mode", ""))[:10],
        "dwell_ms": body.get("dwell_ms"),
        "calib_error_px": body.get("calib_error_px"),
        "keys": keys[:200],
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


# ---------- hearing the caregiver ----------

class Listener:
    """The caregiver's line, heard instead of typed: offline speech-to-text (faster-whisper, Whisper base.en).

    Loads in the background at start-up. Audio is decoded with ffmpeg and transcribed in memory; nothing is
    saved. English only for now. Needs `pip install faster-whisper` and ffmpeg; without them the app simply
    has no Listen button.
    """
    MODEL = "base.en"

    def __init__(self) -> None:
        self.model = None
        self.error = None
        self.lock = threading.Lock()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(self.MODEL, device="cpu", compute_type="int8", cpu_threads=4)
        except Exception as e:  # not installed, or the model can't be fetched: listening is just unavailable
            self.error = f"{type(e).__name__}: {e}"
            print(f"listening off: {self.error}", file=sys.stderr)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def transcribe(self, audio: bytes) -> str:
        if self.model is None:
            raise RuntimeError(self.error or "still loading, try again in a few seconds")
        import numpy as np
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
                              "-f", "s16le", "pipe:1"], input=audio, capture_output=True, check=True, timeout=30).stdout
        pcm = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        with self.lock:
            segments, _ = self.model.transcribe(pcm, language="en", beam_size=1, vad_filter=True)
            return " ".join(seg.text.strip() for seg in segments).strip()


# ---------- HTTP ----------

class Handler(SimpleHTTPRequestHandler):
    decoder = None  # set in main()
    listener = None  # set in main(); None when listening is off

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DEMO), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, code: int, obj) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/personal":
            return self._json(200, {"phrases": load_personal()})
        if self.path == "/api/config":
            return self._json(200, {"backend": self.decoder.name, "mock": isinstance(self.decoder, MockDecoder),
                                    "listen": self.listener is not None and self.listener.error is None})
        url = urlparse(self.path)
        if url.path == "/api/prompts":
            # Resume per volunteer: only the prompts THIS participant has already saved.
            who = (parse_qs(url.query).get("participant") or [""])[0].strip().upper()
            rows = load_jsonl(str(SESSIONS)) if SESSIONS.exists() else []
            saved = sorted({r.get("prompt_id", r["id"]) for r in rows if r.get("participant") == who})
            return self._json(200, {"prompts": load_prompts(), "saved_ids": saved})
        if self.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        return super().do_GET()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if self.path == "/api/transcribe":  # raw audio from the browser's recorder, not JSON
            if self.listener is None:
                return self._json(503, {"error": "listening is off"})
            if not 0 < n <= MAX_AUDIO:
                return self._json(413, {"error": "audio missing or too long"})
            audio = self.rfile.read(n)
            t0 = time.perf_counter()
            try:
                text = self.listener.transcribe(audio)
            except RuntimeError as e:
                return self._json(503, {"error": str(e)})
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                return self._json(400, {"error": "could not read the audio"})
            return self._json(200, {"text": text[:300], "ms": round((time.perf_counter() - t0) * 1000)})
        if n > MAX_BODY:
            return self._json(413, {"error": "body too large"})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "bad json"})

        if self.path == "/api/decode":
            typed = clean_typed(body.get("typed"))
            if not typed:
                return self._json(400, {"error": "nothing typed"})
            t0 = time.perf_counter()
            try:
                lang = clean_lang(body.get("lang"))
                pred, raw = self.decoder.decode(clean_context(body.get("context")), typed, lang)
                if pred and pred.get("safety_ambiguous") and tuned_version(getattr(self.decoder, "prompt", "")):
                    pred["ask"] = ask_from(pred["candidates"], lang)  # the tuned model writes no question: "A, ya B?" in Hinglish
                if body.get("personal", True):  # off in collect mode, so the test set measures the model alone
                    pred = merge_personal(pred, typed, load_personal())
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
                return self._json(502, {"error": f"model call failed: {e}"})
            ms = round((time.perf_counter() - t0) * 1000)
            return self._json(200, {"pred": pred, "raw": raw, "ms": ms, "backend": self.decoder.name})

        if self.path == "/api/personal":
            return self._json(200, {"phrases": save_personal(body.get("phrases"))})

        if self.path == "/api/gazecheck":  # the 5-dot gaze test: screen coordinates only, for tuning the tracker
            pts = body.get("targets")
            if not isinstance(pts, list) or not 1 <= len(pts) <= 20:
                return self._json(400, {"error": "targets: 1-20 expected"})
            rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **{k: body.get(k) for k in ("screen", "key_px", "summary")},
                   "targets": [{"tx": float(p["tx"]), "ty": float(p["ty"]),
                                "samples": [[float(a), float(b), float(c)] for a, b, c in (p.get("samples") or [])[:400]]}
                               for p in pts]}
            GAZE_CHECKS.parent.mkdir(parents=True, exist_ok=True)
            with GAZE_CHECKS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            return self._json(200, {"ok": True})

        if self.path == "/api/collect":
            try:
                rec = make_record(body)
            except ValueError as e:
                return self._json(400, {"error": str(e)})
            SESSIONS.parent.mkdir(parents=True, exist_ok=True)
            with SESSIONS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            return self._json(200, {"ok": True, "slips": rec["slips"]})

        return self._json(404, {"error": "not found"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="no model; nearest gate phrase (UI testing only)")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8081", help="OpenAI-compatible server (llama-server)")
    ap.add_argument("--prompt", choices=["tuned", "tuned_v2", "fewshot"], default="tuned_v2",
                    help="tuned_v2 = fine-tuned EyeMeanIt prompt (v2-v4 models); tuned = v1 model; fewshot = base-model 5-shot prompt")
    ap.add_argument("--engine", choices=["llamacpp", "openai"], default="llamacpp",
                    help="llamacpp = llama-server raw /completion with cache warm-up (fast on CPU); "
                         "openai = any OpenAI-compatible chat endpoint (vLLM etc.)")
    ap.add_argument("--model", default=None, help="model name to send, if the server needs one")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-listen", action="store_true", help="no Listen button (offline speech-to-text for the caregiver)")
    a = ap.parse_args()
    if not a.no_listen:
        Handler.listener = Listener()
    if a.mock:
        Handler.decoder = MockDecoder()
    elif a.engine == "llamacpp":
        Handler.decoder = LlamaCppDecoder(a.llm_url, a.prompt)
    else:
        Handler.decoder = LlamaDecoder(a.llm_url, a.prompt, a.model)
    print(f"EyeMeanIt demo on http://{a.host}:{a.port}  backend: {Handler.decoder.name}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
