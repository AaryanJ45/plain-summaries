"""Generate summaries locally with fine-tuned checkpoints in models/.

The Colab notebooks already write predictions for SciTechNews test and the
recent papers; use this when you add recent papers after training.

    python scripts/run_local_models.py --system bart --dataset recent
"""
import argparse
from pathlib import Path

from plainsum import seq2seq
from plainsum.data import load_recent_papers, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIRS = {"bart": ROOT / "models/bart-scitechnews", "flan_t5": ROOT / "models/flan-t5-scitechnews",
              "bart_base_clean": ROOT / "models/bart-base-clean-scitechnews",
              "bart_base_subset": ROOT / "models/bart-base-control-scitechnews",
              "flan_t5_clean": ROOT / "models/flan-t5-clean-scitechnews"}
BASE_SYSTEM = {"bart_base_clean": "bart", "bart_base_subset": "bart", "flan_t5_clean": "flan_t5"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(MODEL_DIRS), required=True)
    parser.add_argument("--dataset", choices=["scitechnews", "recent"], default="recent")
    parser.add_argument("--subset", action="store_true", help="only the ids in data/eval_subset_ids.txt")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    if args.dataset == "recent":
        examples = load_recent_papers(ROOT / "data/recent_papers/papers.jsonl")
    else:
        examples = read_jsonl(ROOT / "data/scitechnews_test.jsonl")
        if args.subset:
            keep = set((ROOT / "data/eval_subset_ids.txt").read_text().split())
            examples = [ex for ex in examples if ex["id"] in keep]

    model, tokenizer = seq2seq.load(str(MODEL_DIRS[args.system]))
    summaries = seq2seq.generate(model, tokenizer, [ex["source"] for ex in examples],
                                 BASE_SYSTEM.get(args.system, args.system), args.batch_size)
    out = ROOT / f"results/predictions/{args.system}_{args.dataset}.jsonl"
    write_jsonl(out, [{"id": ex["id"], "summary": s} for ex, s in zip(examples, summaries)])
    print(f"wrote {len(summaries)} summaries -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
