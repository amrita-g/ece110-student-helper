"""Second search test: score retrieval on the SFT seed questions by exact chunk id.

Every seed example lists the chunk(s) its reply cites ("evidence"), so a search is correct
when one of those chunk ids is in the top k. No text matching is involved, so the check is exact.
This uses ~230 questions written separately from retrieval_questions.jsonl (a second, larger set).

Follow-up questions are searched the way the tutor searches them (earlier questions + new one).
No language model is needed. Run from the project folder (.venv):
    python -m src.evaluation.evaluate_retrieval_seeds
Writes results/2_retrieval/retrieval_seeds_summary.csv and results/2_retrieval/retrieval_seeds_misses.csv (the misses, for hand review).
"""
from collections import defaultdict
from contextlib import redirect_stdout
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from prompts import followup_search_query  # noqa: E402
from search import Searcher  # noqa: E402

SEED_FILE = Path("data/train/seed_examples.jsonl")
RESULTS = Path("results")
TOP_K = 5


def main():
    seeds = [json.loads(line) for line in SEED_FILE.open(encoding="utf-8") if line.strip()]
    seeds = [s for s in seeds if s["evidence"]]          # only questions the handout answers
    with redirect_stdout(sys.stderr):
        searcher = Searcher("sections")
    known = {c["chunk_id"] for c in searcher.chunks}
    stale = [s["id"] for s in seeds if not set(s["evidence"]) <= known]
    if stale:
        raise SystemExit(f"Evidence chunk ids not in chunks_sections.jsonl (chunks rebuilt?): {stale[:10]}")

    rows, misses = [], []
    for mode in ("dense", "bm25", "hybrid"):
        ranks, by_lab = [], defaultdict(list)
        for s in seeds:
            history = [tuple(t) for t in s.get("history", [])]
            query = followup_search_query(history, s["question"]) if history else s["question"]
            results = searcher.search(query, s["lab"], mode=mode, top_k=TOP_K, log=False)
            ids = [r["chunk_id"] for r in results]
            rank = next((i for i, cid in enumerate(ids, 1) if cid in s["evidence"]), 0)
            ranks.append(rank)
            by_lab[s["lab"]].append(rank)
            if mode == "hybrid" and not 1 <= rank <= 3:
                misses.append({"id": s["id"], "lab": s["lab"], "rank_in_top5": rank or "", "question": s["question"],
                               "expected": " ".join(s["evidence"]),
                               "got_top3": " | ".join(f"{r['chunk_id']} {r.get('section', '')}" for r in results[:3])})

        def stats(rs):
            n = len(rs)
            return (round(sum(r == 1 for r in rs) / n, 3), round(sum(1 <= r <= 3 for r in rs) / n, 3),
                    round(sum(r >= 1 for r in rs) / n, 3), round(sum(1 / r for r in rs if r) / n, 3))
        for lab, rs in [("all", ranks), *sorted(by_lab.items())]:
            h1, h3, h5, mrr = stats(rs)
            rows.append({"mode": mode, "lab": lab, "questions": len(rs), "hit_at_1": h1, "hit_at_3": h3,
                         "hit_at_5": h5, "mrr_at_5": mrr})

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "retrieval_seeds_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (RESULTS / "retrieval_seeds_misses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(misses[0]) if misses else ["id"]); w.writeheader(); w.writerows(misses)

    print(f"{'mode':7} {'lab':>4} {'n':>4} {'Hit@1':>6} {'Hit@3':>6} {'Hit@5':>6} {'MRR@5':>6}")
    for r in rows:
        print(f"{r['mode']:7} {r['lab']:>4} {r['questions']:>4} {r['hit_at_1']:>6} {r['hit_at_3']:>6} {r['hit_at_5']:>6} {r['mrr_at_5']:>6}")
    print(f"\nHybrid misses (not in top 3): {len(misses)} -> {RESULTS / 'retrieval_seeds_misses.csv'}")


if __name__ == "__main__":
    main()