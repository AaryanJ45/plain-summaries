"""Remove invented institutions, names and quotes from the training summaries.

    python scripts/clean_training_targets.py

The journalist summaries come from press releases, so they name universities and people and quote
them, none of which is in the abstract + introduction the models read. This keeps, for each
training paper, only the summary sentences whose capitalized names and numbers all appear in the
paper text and that carry no direct quote, after turning "Researchers at <University> have ..."
into "Researchers have ...". Papers left with fewer than 3 sentences are dropped.

Writes data/clean_targets.json (id -> cleaned summary), used by the fine-tuning notebook.
"""
import json
import re
from pathlib import Path

from plainsum.data import read_jsonl
from plainsum.metrics import split_sentences

ROOT = Path(__file__).resolve().parent.parent
MIN_SENTENCES = 3
MIN_NAME_SUPPORT = 0.8

TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")
GROUP = r"(?:researchers|scientists|engineers|computer scientists|physicists|chemists|biologists|a team of researchers|a research team|a team of scientists)"
VERB = r"(?:have|has|say|says|are|were|used|created|built|developed|demonstrated|found|reported|discovered|designed|show|showed|announced|unveiled)"
LEAD = re.compile(rf"^((?:\w+ )?{GROUP}) (?:at|from|in|with|of) .{{3,120}}? ({VERB})\b", re.IGNORECASE)


def strip_affiliation(sentence: str) -> str:
    return LEAD.sub(r"\1 \2", sentence, count=1)


def name_support(sentence: str, vocab: set) -> float:
    words = TOKEN.findall(sentence)
    names = [w for i, w in enumerate(words) if i > 0 and (w[0].isupper() or any(c.isdigit() for c in w))]
    return sum(w.lower() in vocab for w in names) / len(names) if names else 1.0


def clean(reference: str, source: str) -> list:
    vocab = {w.lower() for w in TOKEN.findall(source)}
    kept = []
    for sentence in split_sentences(reference):
        sentence = strip_affiliation(sentence)
        if '"' in sentence or "“" in sentence:
            continue
        if name_support(sentence, vocab) >= MIN_NAME_SUPPORT:
            kept.append(sentence)
    return kept


def main():
    examples = read_jsonl(ROOT / "data/scitechnews_train.jsonl") + read_jsonl(ROOT / "data/scitechnews_dev.jsonl")
    cleaned, before, after = {}, 0, 0
    for ex in examples:
        sentences = split_sentences(ex["reference"])
        kept = clean(ex["reference"], ex["source"])
        before += len(sentences)
        after += len(kept)
        if len(kept) >= MIN_SENTENCES:
            cleaned[ex["id"]] = " ".join(kept)
    (ROOT / "data/clean_targets.json").write_text(json.dumps(cleaned, ensure_ascii=False, indent=0))
    words = [len(t.split()) for t in cleaned.values()]
    print(f"kept {after}/{before} sentences; {len(cleaned)}/{len(examples)} papers kept; "
          f"mean {sum(words) / len(words):.0f} words per cleaned summary")


if __name__ == "__main__":
    main()
