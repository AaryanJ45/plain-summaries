"""SciTechNews loading and the input format shared by every system.

Every system (BART, Flan-T5, Gemini) sees exactly the same source text:
the paper's abstract followed by its introduction, cut to MAX_INPUT_WORDS.
That keeps the comparison fair, since BART can only read ~1024 tokens.
"""
import json
import random
import re
from pathlib import Path

HF_REPO = "ronaldahmed/scitechnews"
SPLIT_FILES = {"train": "train.json", "validation": "valid.json", "test": "test.json"}

# ~700 words of scientific prose is just under 1024 BART tokens.
MAX_INPUT_WORDS = 700

# SciTechNews only has paper text in its validation and test splits (the
# train split is press-release-only), so we train on validation, as the
# dataset authors did, and hold out a slice of it for model selection.
DEV_SIZE = 100
SEED = 42


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def truncate_words(text: str, max_words: int = MAX_INPUT_WORDS) -> str:
    words = normalize_ws(text).split(" ")
    return " ".join(words[:max_words])


def build_input(text: str) -> str:
    """The exact source text every system receives."""
    return truncate_words(text)


def find_introduction(sections: list, names: list) -> str:
    for section, name in zip(sections or [], names or []):
        if "intro" in (name or "").lower():
            return section
    return sections[0] if sections else ""


def strip_placeholders(text: str) -> str:
    """Drop the @xcite/@xmath citation and math placeholders that ~75% of
    SciTechNews papers contain ("the GIS margin @xcite0 @xcite1.")."""
    return re.sub(r"\s*@x(?:cite|math)\w*", "", text)


def record_to_example(record: dict) -> dict:
    intro = find_introduction(record.get("sc-sections"), record.get("sc-section_names"))
    source = strip_placeholders(record["sc-abstract"] + "\n" + intro)
    return {
        "id": str(record["id"]),
        "title": normalize_ws(record.get("sc-title", "")),
        "source": build_input(source),
        "reference": normalize_ws(record["pr-summary"]),
    }


def download_split(split: str, cache_dir=None) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(HF_REPO, SPLIT_FILES[split], repo_type="dataset", cache_dir=cache_dir)
    return Path(path)


def load_scitechnews(split: str, cache_dir=None) -> list:
    """Paper -> journalist summary examples for one SciTechNews split."""
    examples = []
    with open(download_split(split, cache_dir), encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record.get("sc-abstract") and record.get("pr-summary"):
                examples.append(record_to_example(record))
    return examples


def train_dev_split(examples: list, dev_size: int = DEV_SIZE, seed: int = SEED):
    shuffled = examples[:]
    random.Random(seed).shuffle(shuffled)
    return shuffled[dev_size:], shuffled[:dev_size]


def eval_subset_ids(test_examples: list, size: int = 300, seed: int = SEED) -> list:
    """A fixed random sample of test ids, for when the Gemini free tier can't
    cover the whole test set. Kept in test-file order."""
    ids = [ex["id"] for ex in test_examples]
    chosen = set(random.Random(seed).sample(ids, min(size, len(ids))))
    return [i for i in ids if i in chosen]


def load_recent_papers(path) -> list:
    """Recent papers file: one JSON object per line with id, title, text,
    and optionally url and buzzwords (a list of terms to check)."""
    examples = []
    for row in read_jsonl(path):
        examples.append({
            "id": str(row["id"]),
            "title": normalize_ws(row.get("title", "")),
            "source": build_input(row["text"]),
            "reference": None,
            "buzzwords": row.get("buzzwords") or None,
        })
    return examples


def read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path, row) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
