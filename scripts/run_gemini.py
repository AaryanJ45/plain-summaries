"""Generate Gemini summaries. Safe to stop and rerun: finished ids are skipped,
so a run can continue the next day when the free-tier daily quota resets.

    python scripts/run_gemini.py --dataset scitechnews --subset      # 300-paper eval subset
    python scripts/run_gemini.py --dataset recent                    # data/recent_papers/papers.jsonl
    python scripts/run_gemini.py --dataset scitechnews --prompt guided

Output: results/predictions/gemini-<prompt>_<dataset>.jsonl

Every call's token usage is appended to results/gemini_usage.jsonl. With --max-cost the run stops
once the estimated total spend (all runs together, at --price-in/--price-out dollars per million
tokens) reaches that many dollars.
"""
import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from plainsum.data import append_jsonl, load_recent_papers, read_jsonl
from plainsum.gemini import DEFAULT_MODEL, PROMPTS, GeminiSummarizer, QuotaExhausted

ROOT = Path(__file__).resolve().parent.parent


def load_examples(dataset: str, subset: bool) -> list:
    if dataset == "recent":
        return load_recent_papers(ROOT / "data/recent_papers/papers.jsonl")
    examples = read_jsonl(ROOT / "data/scitechnews_test.jsonl")
    if subset:
        keep = set((ROOT / "data/eval_subset_ids.txt").read_text().split())
        examples = [ex for ex in examples if ex["id"] in keep]
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scitechnews", "recent"], default="scitechnews")
    parser.add_argument("--subset", action="store_true", help="only the ids in data/eval_subset_ids.txt")
    parser.add_argument("--prompt", choices=sorted(PROMPTS), default="basic")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rpm", type=float, default=8, help="requests per minute (stay under your tier's limit)")
    parser.add_argument("--max-cost", type=float, help="stop when the estimated total spend reaches this many dollars")
    parser.add_argument("--price-in", type=float, default=1.50, help="dollars per million input tokens (default: the higher Jan 2027 rate, to be safe)")
    parser.add_argument("--price-out", type=float, default=7.50, help="dollars per million output tokens")
    parser.add_argument("--limit", type=int, help="stop after this many new summaries")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    out = ROOT / f"results/predictions/gemini-{args.prompt}_{args.dataset}.jsonl"
    done = {row["id"] for row in read_jsonl(out)} if out.exists() else set()
    todo = [ex for ex in load_examples(args.dataset, args.subset) if ex["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already done, {len(todo)} to go -> {out.relative_to(ROOT)}")

    usage_log = ROOT / "results/gemini_usage.jsonl"

    def spent() -> float:
        rows = read_jsonl(usage_log) if usage_log.exists() else []
        return sum(r["input"] * args.price_in + r["output"] * args.price_out for r in rows) / 1e6

    summarizer = GeminiSummarizer(model=args.model, prompt=args.prompt, requests_per_minute=args.rpm)
    for i, ex in enumerate(todo, 1):
        if args.max_cost is not None and spent() >= args.max_cost:
            print(f"\nStopped: estimated spend ${spent():.2f} reached --max-cost ${args.max_cost:.2f}.")
            sys.exit(1)
        try:
            summary = summarizer.summarize(ex["source"])
        except QuotaExhausted as e:
            print(f"\nStopped: {e}\nProgress is saved; rerun the same command later to continue.")
            sys.exit(1)
        append_jsonl(out, {"id": ex["id"], "summary": summary, "model": args.model})
        tokens_in, tokens_out = summarizer.last_usage
        append_jsonl(usage_log, {"run": out.name, "id": ex["id"], "input": tokens_in, "output": tokens_out})
        print(f"[{i}/{len(todo)}] {ex['id']} (${spent():.2f} so far): {summary[:80]}...")


if __name__ == "__main__":
    main()
