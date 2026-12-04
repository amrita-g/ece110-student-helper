"""Benchmark page and section retrieval across dense, BM25, and hybrid search."""
from contextlib import redirect_stdout
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.rag.search import Searcher


def normalize(text):
    return " ".join(text.casefold().split())


def evidence_rank(results, references):
    for rank, result in enumerate(results, 1):
        content = normalize(result["content"])
        if any(
            result["source"] == ref["source"]
            and normalize(ref["evidence_text"]) in content
            for ref in references
        ):
            return rank
    return 0


def main():
    dataset = Path("data/evaluation/retrieval_questions.jsonl")
    questions = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines()]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["chunks", "method", "questions", "hit_at_1", "hit_at_3", "mrr_at_5", "mean_search_ms"])

    for chunks in ("sections", "pages"):
        with redirect_stdout(sys.stderr):
            searcher = Searcher(chunks)
        for method in ("dense", "bm25", "hybrid"):
            warmup = questions[0]
            searcher.search(warmup["question"], warmup["current_lab"], mode=method, top_k=5, log=False)
            ranks, times = [], []
            for item in questions:
                start = perf_counter()
                results = searcher.search(
                    item["question"], item["current_lab"], mode=method, top_k=5, log=False,
                )
                times.append((perf_counter() - start) * 1000)
                ranks.append(evidence_rank(results, item["expected_sources"]))

            writer.writerow([
                chunks, method, len(questions),
                f"{mean(rank == 1 for rank in ranks):.4f}",
                f"{mean(1 <= rank <= 3 for rank in ranks):.4f}",
                f"{mean(1 / rank if rank else 0 for rank in ranks):.4f}",
                f"{mean(times):.3f}",
            ])


if __name__ == "__main__":
    main()
