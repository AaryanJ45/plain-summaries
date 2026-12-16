"""Add recent arXiv papers to data/recent_papers/papers.jsonl.

    python scripts/fetch_arxiv.py 2603.01234 2605.04321 ...

For each id it pulls the title and abstract from the arXiv API, downloads the
PDF, and keeps the start of the introduction, giving the same abstract +
introduction input SciTechNews uses. PDF text extraction is imperfect, so skim
the "text" field of new rows. Waits 3 seconds between requests, as arXiv asks.

Optional: add "buzzwords": ["term", ...] to a row to score those exact terms
for Q3 instead of the automatically detected jargon.
"""
import argparse
import io
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
from pypdf import PdfReader

from plainsum.data import append_jsonl, normalize_ws, read_jsonl

OUT = Path(__file__).resolve().parent.parent / "data/recent_papers/papers.jsonl"
ATOM = "{http://www.w3.org/2005/Atom}"
HEADERS = {"User-Agent": "plain-summaries class project (arXiv API)"}
INTRO_WORDS = 800


def arxiv_metadata(arxiv_id: str) -> dict:
    r = requests.get("https://export.arxiv.org/api/query", params={"id_list": arxiv_id}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    entry = ET.fromstring(r.text).find(f"{ATOM}entry")
    if entry is None or entry.find(f"{ATOM}title") is None:
        raise ValueError(f"arXiv has no paper {arxiv_id}")
    return {
        "title": normalize_ws(entry.findtext(f"{ATOM}title")),
        "abstract": normalize_ws(entry.findtext(f"{ATOM}summary")),
        "published": entry.findtext(f"{ATOM}published")[:10],
    }


def introduction(arxiv_id: str) -> str:
    r = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", headers=HEADERS, timeout=60)
    r.raise_for_status()
    text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(r.content)).pages[:6])
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # rejoin words hyphenated across lines
    match = re.search(r"(?:^|\n)\s*(?:1|I)?\.?\s*Introduction\s*\n", text, re.IGNORECASE)
    if not match:
        return ""
    return " ".join(normalize_ws(text[match.end():]).split(" ")[:INTRO_WORDS])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()

    existing = {row["id"] for row in read_jsonl(OUT)} if OUT.exists() else set()
    for n, arxiv_id in enumerate(args.ids):
        if arxiv_id in existing:
            print(f"{arxiv_id}: already in {OUT.name}")
            continue
        if n:
            time.sleep(3)
        meta = arxiv_metadata(arxiv_id)
        time.sleep(3)
        intro = introduction(arxiv_id)
        append_jsonl(OUT, {
            "id": arxiv_id,
            "title": meta["title"],
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "published": meta["published"],
            "text": meta["abstract"] + "\n" + intro,
        })
        note = "" if intro else "  (no introduction found; abstract only, consider pasting it in)"
        print(f"{arxiv_id} [{meta['published']}] {meta['title'][:70]}{note}")


if __name__ == "__main__":
    main()
