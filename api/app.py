"""Local API behind the demo page: runs the fine-tuned models, calls Gemini,
and scores every summary with the same metrics as scripts/evaluate.py.

    uvicorn api.app:app --reload        # then open http://127.0.0.1:8000
"""
import os
import random
import threading
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from plainsum import seq2seq
from plainsum.data import MAX_INPUT_WORDS, build_input, read_jsonl
from plainsum.gemini import DEFAULT_MODEL, GeminiSummarizer
from plainsum.metrics import CertaintyScorer, NLIScorer, score_summary, split_sentences

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

MODEL_DIRS = {"bart": ROOT / "models/bart-scitechnews", "flan_t5": ROOT / "models/flan-t5-scitechnews"}
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
SYSTEMS = {
    "bart": "BART-large (fine-tuned)",
    "flan_t5": "Flan-T5-base (fine-tuned)",
    "gemini-basic": f"{GEMINI_MODEL} (basic prompt)",
    "gemini-guided": f"{GEMINI_MODEL} (guided prompt)",
}

app = FastAPI(title="Plain Summaries")
_loaded = {}
_lock = threading.Lock()


def _get(name: str, factory):
    """Load each model once, on first use."""
    with _lock:
        if name not in _loaded:
            _loaded[name] = factory()
        return _loaded[name]


def _unavailable_reason(system: str) -> Optional[str]:
    if system in MODEL_DIRS and not (MODEL_DIRS[system] / "config.json").exists():
        return f"No model in {MODEL_DIRS[system].relative_to(ROOT)}/ yet (train it in Colab, then download it there)."
    if system.startswith("gemini") and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        return "Set GEMINI_API_KEY in .env."
    return None


def _summarize(system: str, source: str) -> str:
    if system in MODEL_DIRS:
        model, tokenizer = _get(system, lambda: seq2seq.load(str(MODEL_DIRS[system])))
        return seq2seq.generate(model, tokenizer, [source], system)[0]
    prompt = system.split("-", 1)[1]
    gemini = _get(system, lambda: GeminiSummarizer(model=GEMINI_MODEL, prompt=prompt, requests_per_minute=10))
    return gemini.summarize(source)


class SummarizeRequest(BaseModel):
    text: str = Field(min_length=50)
    systems: list[str]
    reference: Optional[str] = None
    buzzwords: Optional[list[str]] = None
    fact_check: bool = True
    certainty: bool = False


@app.get("/api/systems")
def systems():
    return [{"id": s, "label": label, "unavailable": _unavailable_reason(s)} for s, label in SYSTEMS.items()]


@app.get("/api/example")
def example():
    """A random SciTechNews test paper with its journalist summary."""
    path = ROOT / "data/scitechnews_test.jsonl"
    if not path.exists():
        raise HTTPException(404, "Run scripts/prepare_data.py first.")
    ex = random.choice(read_jsonl(path))
    return {"title": ex["title"], "text": ex["source"], "reference": ex["reference"]}


@app.post("/api/summarize")
def summarize(req: SummarizeRequest):
    unknown = [s for s in req.systems if s not in SYSTEMS]
    if unknown or not req.systems:
        raise HTTPException(400, f"Choose systems from {list(SYSTEMS)}.")
    source = build_input(req.text)
    nli = _get("nli", NLIScorer) if req.fact_check else None
    certainty = _get("certainty", CertaintyScorer) if req.certainty else None
    buzzwords = [b.strip() for b in req.buzzwords or [] if b.strip()] or None

    results = []
    for system in req.systems:
        result = {"system": system, "label": SYSTEMS[system]}
        reason = _unavailable_reason(system)
        if reason:
            results.append({**result, "error": reason})
            continue
        try:
            start = time.perf_counter()
            summary = _summarize(system, source)
            result["seconds"] = round(time.perf_counter() - start, 1)
            metrics = score_summary(summary, source, reference=req.reference or None, buzzwords=buzzwords,
                                    nli=nli, certainty=certainty)
            sentences = metrics.pop("sentence_support", None) or [
                {"sentence": s, "support": None} for s in split_sentences(summary)]
            results.append({**result, "summary": summary, "sentences": sentences,
                            "terms": metrics.pop("terms"), "metrics": metrics})
        except Exception as e:  # one failing system (e.g. Gemini quota) shouldn't sink the others
            results.append({**result, "error": f"{type(e).__name__}: {e}"})

    words = len(req.text.split())
    return {"source": source, "source_words": words, "truncated": words > MAX_INPUT_WORDS, "results": results}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
