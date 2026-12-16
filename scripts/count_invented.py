"""Count invented quotes and names in each system's summaries.

    python scripts/count_invented.py scitechnews

Per system, over the papers every system summarized:
  quote_rate           share of summaries containing a direct quote
  names_not_in_paper   mean number of capitalized words (not at the start of a sentence) that never
                       appear in the paper text
  org_not_in_paper     share of summaries naming an organization (University, Institute, ...) with a
                       word that is not in the paper text
"""
import csv
import re
import sys
from pathlib import Path

from plainsum.data import load_recent_papers, read_jsonl
from plainsum.metrics import split_sentences

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results/predictions"
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")
ORG = re.compile(r"\b(?:[A-Z][\w'-]*\s+){0,3}(?:University|Institute|Laboratory|Laboratories|College|Lab|Center|Centre|Academy|Corporation)\b(?:\s+of\s+(?:[A-Z][\w'-]*\s*){1,3})?")


def unsupported_names(summary: str, vocab: set) -> int:
    count = 0
    for sentence in split_sentences(summary):
        words = TOKEN.findall(sentence)
        count += sum(1 for i, w in enumerate(words) if i > 0 and w[0].isupper() and w.lower() not in vocab)
    return count


def invented_org(summary: str, vocab: set) -> bool:
    return any(w.lower() not in vocab for m in ORG.finditer(summary) for w in TOKEN.findall(m.group()))


def main(dataset: str):
    if dataset == "recent":
        examples = {ex["id"]: ex for ex in load_recent_papers(ROOT / "data/recent_papers/papers.jsonl")}
    else:
        examples = {ex["id"]: ex for ex in read_jsonl(ROOT / "data/scitechnews_test.jsonl")}
    systems = sorted(p.stem.rsplit("_", 1)[0] for p in PRED_DIR.glob(f"*_{dataset}.jsonl"))
    preds = {s: {r["id"]: r["summary"] for r in read_jsonl(PRED_DIR / f"{s}_{dataset}.jsonl")} for s in systems}
    ids = [i for i in examples if all(i in p for p in preds.values())]
    rows = []
    for s in systems:
        vocab_of = lambda i: {w.lower() for w in TOKEN.findall(examples[i]["source"])}
        texts = [preds[s][i] for i in ids]
        rows.append({
            "system": s,
            "quote_rate": round(sum('"' in t or "“" in t for t in texts) / len(ids), 3),
            "names_not_in_paper": round(sum(unsupported_names(preds[s][i], vocab_of(i)) for i in ids) / len(ids), 2),
            "org_not_in_paper": round(sum(invented_org(preds[s][i], vocab_of(i)) for i in ids) / len(ids), 3),
            "n": len(ids),
        })
    out = ROOT / f"results/invented_{dataset}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(ids)} papers")
    for r in rows:
        print(f"{r['system']:18} quotes {r['quote_rate']:.2f}  names not in paper {r['names_not_in_paper']:5.2f}  org not in paper {r['org_not_in_paper']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "scitechnews")
