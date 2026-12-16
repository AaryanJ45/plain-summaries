"""Score every system's predictions and write the results tables.

    python scripts/evaluate.py --dataset scitechnews
    python scripts/evaluate.py --dataset recent --certainty
    python scripts/evaluate.py --dataset scitechnews --no-nli          # fast, skips factuality model

Reads results/predictions/<system>_<dataset>.jsonl. Only papers that every
system summarized are scored, so all systems are compared on the same set.
On SciTechNews the journalist-written summaries are scored as an extra
"journalist" row: a human baseline for readability, jargon, hype and factuality.

Writes results/scores_<dataset>.jsonl (per paper) and
results/summary_<dataset>.{md,csv} (means with 95% bootstrap CIs).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from plainsum.data import load_recent_papers, read_jsonl, write_jsonl
from plainsum.metrics import DEFAULT_NLI_MODEL, CertaintyScorer, NLIScorer, score_summary

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "results/predictions"

# (column, question, higher_is_better) in table order.
COLUMNS = [
    ("rouge1", "Q1 journalist", True), ("rouge2", "Q1 journalist", True), ("rougeLsum", "Q1 journalist", True),
    ("fk_grade", "Q2 readability", False), ("grade_drop", "Q2 readability", True),
    ("jargon_explained_rate", "Q3 buzzwords", True), ("unexplained_jargon_per_100w", "Q3 buzzwords", False),
    ("source_jargon_kept", "Q3 buzzwords", None),
    ("hype_shift", "Q4 hype", None), ("abs_hype_shift", "Q4 hype", False),
    ("certainty_shift", "Q4 hype", None), ("abs_certainty_shift", "Q4 hype", False),
    ("factual_support", "Q5 factuality", True), ("supported_sentence_rate", "Q5 factuality", True),
    ("number_precision", "Q5 factuality", True),
    ("words", "length", None),
]


def bootstrap_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scitechnews", "recent"], default="scitechnews")
    parser.add_argument("--systems", nargs="*", help="default: every predictions file for the dataset")
    parser.add_argument("--no-nli", action="store_true", help="skip the NLI factuality model")
    parser.add_argument("--nli-model", default=DEFAULT_NLI_MODEL)
    parser.add_argument("--certainty", action="store_true", help="also run the sentence-certainty model (Q4)")
    parser.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    args = parser.parse_args()

    if args.dataset == "recent":
        examples = {ex["id"]: ex for ex in load_recent_papers(ROOT / "data/recent_papers/papers.jsonl")}
    else:
        examples = {ex["id"]: ex for ex in read_jsonl(ROOT / "data/scitechnews_test.jsonl")}

    systems = args.systems or sorted(p.stem.rsplit("_", 1)[0] for p in PRED_DIR.glob(f"*_{args.dataset}.jsonl"))
    if not systems:
        raise SystemExit(f"No predictions in {PRED_DIR} for {args.dataset}.")
    predictions = {s: {r["id"]: r["summary"] for r in read_jsonl(PRED_DIR / f"{s}_{args.dataset}.jsonl")}
                   for s in systems}
    ids = [i for i in examples if all(i in p for p in predictions.values())]
    if args.dataset == "scitechnews":
        predictions["journalist"] = {i: examples[i]["reference"] for i in ids}
        systems = systems + ["journalist"]
    print(f"Scoring {len(ids)} papers summarized by all of: {', '.join(systems)}")

    nli = None if args.no_nli else NLIScorer(args.nli_model, device=args.device)
    certainty = CertaintyScorer(device=args.device) if args.certainty else None

    rows = []
    for system in systems:
        for n, i in enumerate(ids, 1):
            ex = examples[i]
            reference = None if system == "journalist" else ex.get("reference")
            scores = score_summary(predictions[system][i], ex["source"], reference=reference,
                                   buzzwords=ex.get("buzzwords"), nli=nli, certainty=certainty)
            scores = {k: v for k, v in scores.items() if not isinstance(v, list)}
            scores["abs_hype_shift"] = abs(scores["hype_shift"])
            if "certainty_shift" in scores:
                scores["abs_certainty_shift"] = abs(scores["certainty_shift"])
            rows.append({"system": system, "id": i, **scores})
            if n % 100 == 0:
                print(f"  {system}: {n}/{len(ids)}")
    write_jsonl(ROOT / f"results/scores_{args.dataset}.jsonl", rows)

    columns = [c for c in COLUMNS if any(r.get(c[0]) is not None for r in rows)]
    table = []
    for system in systems:
        line = {"system": system}
        for col, _, _ in columns:
            values = np.array([r[col] for r in rows if r["system"] == system and r.get(col) is not None], float)
            if len(values):
                low, high = bootstrap_ci(values)
                line[col] = (values.mean(), low, high, len(values))
        table.append(line)

    with open(ROOT / f"results/summary_{args.dataset}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "metric", "question", "mean", "ci_low", "ci_high", "n"])
        for line in table:
            for col, question, _ in columns:
                if col in line:
                    writer.writerow([line["system"], col, question, *[round(v, 4) for v in line[col][:3]], line[col][3]])

    arrows = {True: " ↑", False: " ↓", None: ""}
    md = [f"# Results: {args.dataset} ({len(ids)} papers)", "",
          "Mean [95% bootstrap CI]. ↑ higher is better, ↓ lower is better; unmarked columns are "
          "descriptive (for hype/certainty shift, 0 means the same tone as the paper).", ""]
    md.append("| system | " + " | ".join(f"{q}: {c}{arrows[b]}" for c, q, b in columns) + " |")
    md.append("|---" * (len(columns) + 1) + "|")
    for line in table:
        cells = [f"{line[c][0]:.2f} [{line[c][1]:.2f}, {line[c][2]:.2f}]" if c in line else "–" for c, _, _ in columns]
        md.append(f"| {line['system']} | " + " | ".join(cells) + " |")
    (ROOT / f"results/summary_{args.dataset}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
