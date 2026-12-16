"""Download SciTechNews and write the train/dev/test files every system uses.

    python scripts/prepare_data.py [--subset-size 300]

Writes data/scitechnews_{train,dev,test}.jsonl and data/eval_subset_ids.txt,
a fixed random sample of test ids for when the Gemini free tier can't cover
all 1,000 test papers. Evaluation scores every system on the same ids.
"""
import argparse
from pathlib import Path

from plainsum.data import eval_subset_ids, load_scitechnews, train_dev_split, write_jsonl

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset-size", type=int, default=300)
    args = parser.parse_args()

    train, dev = train_dev_split(load_scitechnews("validation"))
    test = load_scitechnews("test")
    for name, rows in [("train", train), ("dev", dev), ("test", test)]:
        write_jsonl(DATA / f"scitechnews_{name}.jsonl", rows)
        print(f"{name}: {len(rows)} examples")

    subset = eval_subset_ids(test, args.subset_size)
    (DATA / "eval_subset_ids.txt").write_text("\n".join(subset) + "\n")
    print(f"eval subset: {len(subset)} ids -> data/eval_subset_ids.txt")


if __name__ == "__main__":
    main()
