"""Benchmark page and section retrieval across dense, BM25, and hybrid search.

A retrieved chunk counts as correct if it contains the question's evidence text.
Matching is tolerant, so page and section chunks are scored fairly:
  1. Exact match after normalizing both texts: lowercase, re-join hyphen-broken words
     ("elec- trical" -> "electrical"), and ignore spaces and punctuation.
  2. Otherwise, a chunk still counts if it contains at least 80% of the evidence's
     content words (only for evidence with 8+ content words). This covers evidence
     that the chunker formatted differently (e.g. code listings) or that is split
     across two chunks.

Run from the project's main folder:
    python -m src.evaluation.evaluate_retrieval
Prints the results table and saves it to results/retrieval_summary.csv.
"""
from contextlib import redirect_stdout
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.rag.search import CHUNK_FILES, Searcher

QUESTIONS_FILE = Path("data/evaluation/retrieval_questions.jsonl")
OUTPUT_FILE = Path("results/retrieval_summary.csv")
TOP_K = 5
OVERLAP_THRESHOLD = 0.8     # share of evidence content words that must appear in the chunk
MIN_CONTENT_WORDS = 8       # shorter evidence must match exactly (too easy to match by chance)

STOPWORDS = set(
    "a an the to of and or in on at for is are be by it this that with as your you will can "
    "from not if into its their his her was were has have had do does then than so such these "
    "those there which what when where who how use used using".split()
)


# ---------- tolerant text matching ----------

def join_hyphens(text):
    """Lowercase and re-join words a PDF split with a hyphen: 'elec- trical' -> 'electrical'."""
    return re.sub(r"(\w)-\s+(\w)", r"\1\2", text.casefold())


def squash(text):
    """Letters and digits only, so spacing and punctuation differences don't matter."""
    return re.sub(r"[\W_]+", "", join_hyphens(text))


def content_words(text):
    return [w for w in re.findall(r"\w+", join_hyphens(text)) if w not in STOPWORDS]


def contains_evidence(chunk_text, evidence):
    if squash(evidence) in squash(chunk_text):
        return True
    words = content_words(evidence)
    if len(words) < MIN_CONTENT_WORDS:
        return False
    chunk_words = set(content_words(chunk_text))
    return sum(w in chunk_words for w in words) / len(words) >= OVERLAP_THRESHOLD


def is_correct(chunk, references):
    return any(
        chunk["source"] == ref["source"] and contains_evidence(chunk["content"], ref["evidence_text"])
        for ref in references
    )


def evidence_rank(results, references):
    """1-based rank of the first correct chunk in the results, or 0 if none is correct."""
    for rank, result in enumerate(results, 1):
        if is_correct(result, references):
            return rank
    return 0


def unanswerable(chunks, questions):
    """Questions whose evidence is in NO chunk at all: no search method could ever get them right."""
    return [q["id"] for q in questions if not any(is_correct(c, q["expected_sources"]) for c in chunks)]


# ---------- benchmark ----------

def main():
    questions = [json.loads(line) for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = ["chunks", "method", "questions", "hit_at_1", "hit_at_3", "mrr_at_5", "mean_search_ms"]
    rows = []

    for chunks in CHUNK_FILES:
        with redirect_stdout(sys.stderr):
            searcher = Searcher(chunks)

        # Fairness check: every question should be answerable with every chunk version
        missing = unanswerable(searcher.chunks, questions)
        print(f"[{chunks}] answerable questions: {len(questions) - len(missing)}/{len(questions)}"
              + (f"  (not answerable: {', '.join(missing)})" if missing else ""), file=sys.stderr)

        for method in ("dense", "bm25", "hybrid"):
            warmup = questions[0]
            searcher.search(warmup["question"], warmup["current_lab"], mode=method, top_k=TOP_K, log=False)
            ranks, times = [], []
            for item in questions:
                start = perf_counter()
                results = searcher.search(item["question"], item["current_lab"], mode=method, top_k=TOP_K, log=False)
                times.append((perf_counter() - start) * 1000)
                ranks.append(evidence_rank(results, item["expected_sources"]))

            rows.append([
                chunks, method, len(questions),
                f"{mean(rank == 1 for rank in ranks):.4f}",
                f"{mean(1 <= rank <= 3 for rank in ranks):.4f}",
                f"{mean(1 / rank if rank else 0 for rank in ranks):.4f}",
                f"{mean(times):.3f}",
            ])

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    print(f"\nSaved to {OUTPUT_FILE}", file=sys.stderr)


if __name__ == "__main__":
    main()