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
    python -m src.evaluation.evaluate_retrieval_v2
    python -m src.evaluation.evaluate_retrieval_v2 --chunking-only
    python -m src.evaluation.evaluate_retrieval_v2 --chunks sections --methods hybrid rerank \
        --questions data/extra_testing_material/general_lab_manual_questions.jsonl
The full benchmark writes results/2_retrieval/retrieval_summary.csv. Chunking-only checks all
lab-eligible chunks and writes per-question results to results/2_retrieval/chunking_coverage.csv.
"""
import argparse
from contextlib import redirect_stdout
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.rag.search import CHUNK_FILES, Searcher

QUESTIONS_FILE = Path("data/train/retrieval_questions.jsonl")
OUTPUT_FILE = Path("results/2_retrieval/retrieval_summary.csv")
COVERAGE_FILE = Path("results/2_retrieval/chunking_coverage.csv")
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


def evidence_match(chunk_text, evidence):
    """Classify a match so overlap-only results can be reviewed by hand."""
    normalized = squash(evidence)
    if normalized and normalized in squash(chunk_text):
        return "normalized_exact"
    words = content_words(evidence)
    if len(words) >= MIN_CONTENT_WORDS:
        chunk_words = set(content_words(chunk_text))
        if sum(w in chunk_words for w in words) / len(words) >= OVERLAP_THRESHOLD:
            return "word_overlap"
    return "missing"


def contains_evidence(chunk_text, evidence):
    return evidence_match(chunk_text, evidence) != "missing"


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


def chunking_coverage(questions):
    fields = (
        "chunks", "id", "current_lab", "question", "match", "expected_source",
        "expected_page", "expected_evidence", "matched_chunk_id", "matched_page", "matched_section",
    )
    COVERAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with COVERAGE_FILE.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for version, filename in CHUNK_FILES.items():
            by_source = {}
            for line in Path(filename).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    chunk = json.loads(line)
                    by_source.setdefault(chunk["source"], []).append(chunk)

            counts = {"normalized_exact": 0, "word_overlap": 0, "missing": 0}
            for question in questions:
                refs = question["expected_sources"]
                matches = []
                for ref in refs:
                    for chunk in by_source.get(ref["source"], ()):
                        if min(chunk["lab_ids"]) > question["current_lab"]:
                            continue
                        match = evidence_match(chunk["content"], ref["evidence_text"])
                        if match != "missing":
                            matches.append((match, ref, chunk))

                # Preserve the existing any-reference criterion and prefer exact evidence.
                match, ref, chunk = min(
                    matches, key=lambda item: item[0] != "normalized_exact",
                    default=("missing", {}, {}),
                )
                counts[match] += 1
                expected = [ref] if ref else refs
                writer.writerow({
                    "chunks": version,
                    "id": question["id"],
                    "current_lab": question["current_lab"],
                    "question": question["question"],
                    "match": match,
                    "expected_source": " | ".join(r["source"] for r in expected),
                    "expected_page": " | ".join(str(r.get("page", "")) for r in expected),
                    "expected_evidence": " | ".join(r["evidence_text"] for r in expected),
                    "matched_chunk_id": chunk.get("chunk_id", ""),
                    "matched_page": chunk.get("page", ""),
                    "matched_section": chunk.get("section", ""),
                })

            covered = len(questions) - counts["missing"]
            print(f"{version}: {covered}/{len(questions)} covered "
                  f"({counts['normalized_exact']} exact, {counts['word_overlap']} overlap-only, "
                  f"{counts['missing']} missing)")
    print(f"Saved to {COVERAGE_FILE}")


# ---------- benchmark ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunking-only", action="store_true", help="check evidence coverage without running search")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE,
                        help="JSONL with expected_sources (rows without them are skipped)")
    parser.add_argument("--chunks", choices=list(CHUNK_FILES), help="only this chunk version (default: all)")
    parser.add_argument("--methods", nargs="+", default=["dense", "bm25", "hybrid", "rerank"])
    args = parser.parse_args()
    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = [q for q in questions if q.get("expected_sources")]
    if args.chunking_only:
        chunking_coverage(questions)
        return

    header = ["chunks", "method", "questions", "hit_at_1", "hit_at_3", "hit_at_5", "mrr_at_5", "mean_search_ms"]
    rows = []

    for chunks in [args.chunks] if args.chunks else CHUNK_FILES:
        with redirect_stdout(sys.stderr):
            searcher = Searcher(chunks)

        # Fairness check: every question should be answerable with every chunk version
        missing = unanswerable(searcher.chunks, questions)
        print(f"[{chunks}] answerable questions: {len(questions) - len(missing)}/{len(questions)}"
              + (f"  (not answerable: {', '.join(missing)})" if missing else ""), file=sys.stderr)

        for method in args.methods:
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
                f"{mean(rank >= 1 for rank in ranks):.4f}",
                f"{mean(1 / rank if rank else 0 for rank in ranks):.4f}",
                f"{mean(times):.3f}",
            ])

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)

    output = OUTPUT_FILE if args.questions == QUESTIONS_FILE else \
        OUTPUT_FILE.with_name(f"retrieval_summary_{args.questions.stem}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    print(f"\nSaved to {OUTPUT_FILE}", file=sys.stderr)


if __name__ == "__main__":
    main()