"""Tune the tutor's "I don't know" threshold on NON-test questions.

For every question we compute its relevance: the cosine similarity between the
question and the best-matching chunk the student is allowed to see (current lab or
earlier). Questions the material answers should score high; questions it doesn't
cover (deadlines, rooms, later labs, off-topic) should score low.

Questions used (never the held-out test set):
  should answer:     training examples labeled answer_directly / hint_only (first turn only)
                     + the retrieval benchmark questions
  should not answer: training examples labeled say_insufficient / decline_out_of_scope

Rule: pick the HIGHEST threshold that blocks at most 5% of the answerable questions
(wrongly refusing a real question is worse than letting the model handle one more).

Run from the project folder (.venv):
    python -m src.evaluation.tune_threshold
Writes:
    data/course_materials/relevance_threshold.json   (the tutor reads this)
    results/3_answer_gate/threshold_tuning.csv                     (every threshold tried)
    results/3_answer_gate/threshold_scores.csv                     (every question's score)
    results/3_answer_gate/threshold_histogram.png                  (if matplotlib is installed)
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from search import Searcher  # noqa: E402

SEED_FILE = Path("data/train/seed_examples.jsonl")
RETRIEVAL_FILE = Path("data/train/retrieval_questions.jsonl")
OUTPUT = Path("data/course_materials/relevance_threshold.json")
MAX_BLOCKED = 0.0   # at most 5% of answerable questions may be refused


def load_questions():
    questions = {}   # question text -> (lab, should_answer); de-duplicated
    for line in SEED_FILE.open(encoding="utf-8"):
        if not line.strip():
            continue
        example = json.loads(line)
        if example.get("history"):
            continue   # follow-ups skip this check in the tutor too
        if example["behavior"] in {"answer_directly", "hint_only"}:
            questions[example["question"]] = (example["lab"], True)
        elif example["behavior"] in {"say_insufficient", "decline_out_of_scope"}:
            questions[example["question"]] = (example["lab"], False)
    if RETRIEVAL_FILE.exists():
        for line in RETRIEVAL_FILE.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                questions.setdefault(row["question"], (row["current_lab"], True))
    return questions


def main():
    searcher = Searcher("sections")
    questions = load_questions()
    scored = [(q, lab, good, searcher.relevance(q, lab)) for q, (lab, good) in questions.items()]
    good = np.array([s for _, _, g, s in scored if g])
    bad = np.array([s for _, _, g, s in scored if not g])
    print(f"{len(good)} answerable questions, {len(bad)} not-covered / off-topic questions")
    print(f"relevance  answerable: mean {good.mean():.3f}, min {good.min():.3f}")
    print(f"           not covered: mean {bad.mean():.3f}, max {bad.max():.3f}")

    rows = []
    for threshold in np.round(np.arange(0.30, 0.90, 0.01), 2):
        blocked_good = float((good < threshold).mean())
        caught_bad = float((bad < threshold).mean())
        rows.append({"threshold": threshold, "answerable_blocked": round(blocked_good, 3),
                     "not_covered_caught": round(caught_bad, 3),
                     "balanced_accuracy": round(((1 - blocked_good) + caught_bad) / 2, 3)})
    allowed = [r for r in rows if r["answerable_blocked"] <= MAX_BLOCKED]
    best = max(allowed, key=lambda r: r["threshold"]) if allowed else rows[0]

    Path("results").mkdir(exist_ok=True)
    with open("results/3_answer_gate/threshold_tuning.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open("results/3_answer_gate/threshold_scores.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["lab", "should_answer", "relevance", "question"])
        writer.writerows(sorted(((lab, int(g), round(s, 4), q) for q, lab, g, s in scored), key=lambda r: r[2]))
    OUTPUT.write_text(json.dumps({
        "threshold": float(best["threshold"]),
        "rule": f"highest threshold blocking at most {MAX_BLOCKED:.0%} of answerable questions",
        "answerable_blocked": best["answerable_blocked"],
        "not_covered_caught": best["not_covered_caught"],
        "questions": {"answerable": len(good), "not_covered": len(bad)},
    }, indent=2))

    print(f"\nChosen threshold: {best['threshold']:.2f}")
    print(f"  answerable questions refused: {best['answerable_blocked']:.0%}")
    print(f"  not-covered questions caught: {best['not_covered_caught']:.0%}  (the fine-tuned model handles the rest)")
    print(f"Saved {OUTPUT}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed in this environment: no histogram)")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(good.min(), bad.min()) - 0.02, max(good.max(), bad.max()) + 0.02, 30)
    ax.hist(good, bins=bins, alpha=0.7, label="answerable", color="#4C78A8")
    ax.hist(bad, bins=bins, alpha=0.7, label="not covered / off-topic", color="#F58518")
    ax.axvline(best["threshold"], color="gray", linestyle="--")
    ax.annotate(f"threshold {best['threshold']:.2f}", (best["threshold"], ax.get_ylim()[1] * 0.9),
                textcoords="offset points", xytext=(5, 0), fontsize=9, color="gray")
    ax.set_xlabel("Relevance (cosine similarity of best chunk)")
    ax.set_ylabel("Questions")
    ax.set_title("Where the \"I don't know\" threshold falls")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("results/3_answer_gate/threshold_histogram.png", dpi=150)
    print("Saved results/3_answer_gate/threshold_histogram.png")


if __name__ == "__main__":
    main()