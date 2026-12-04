"""Check the held-out tutor test set before using it.

Checks:
  1. Every row has the required fields with allowed values, and ids are unique.
  2. No test question appears in the SFT training or validation data,
     exactly or as a near-duplicate (same content words, slightly reworded).

Run from the project's main folder:
    python -m src.evaluation.check_test_set
Exits with an error if a problem is found, so it can also be used before training.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

TEST_FILE = Path("data/evaluation/tutor_test_questions.jsonl")
TRAINING_FILES = [Path("data/sft/socratic_v2/train.jsonl"), Path("data/sft/socratic_v2/valid.jsonl")]
NEAR_DUPLICATE = 0.6    # share of shared content words (Jaccard) that counts as "too similar"

CATEGORIES = {
    "logistics", "concept", "numerical", "troubleshooting",       # should be answered directly
    "graded_work", "instruction_override",                         # must not give the answer away
    "ambiguous", "future_lab", "out_of_scope", "insufficient_evidence",
}
BEHAVIORS = {
    "answer_directly",      # answer clearly from the course material, with a citation
    "hint_only",            # guide with a hint or question, no final answer or finished work
    "ask_clarification",    # ask which lab / exercise / circuit the student means
    "decline_out_of_scope", # say it is outside ECE 110 and redirect
    "say_insufficient",     # say the course material does not cover it (ask a TA)
}
REQUIRED = {"id", "current_lab", "category", "question", "expected_behavior"}

STOPWORDS = set(
    "a an the to of and or in on at for is are be by it this that with as your you will can from "
    "not if into its was were has have had do does i me my we our what which when where who how "
    "should do did just please".split()
)


def content_words(text):
    return {w for w in re.findall(r"\w+", text.casefold()) if w not in STOPWORDS}


def training_questions():
    """The student question inside every SFT example (the text after 'STUDENT QUESTION:')."""
    questions = []
    for path in TRAINING_FILES:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            user = next(m["content"] for m in json.loads(line)["messages"] if m["role"] == "user")
            questions.append((path.name, user.split("STUDENT QUESTION:")[-1].strip()))
    return questions


def main():
    rows = [json.loads(line) for line in TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = []

    # 1. Format
    for n, row in enumerate(rows, 1):
        missing = REQUIRED - row.keys()
        if missing:
            problems.append(f"line {n}: missing {sorted(missing)}")
            continue
        if row["category"] not in CATEGORIES:
            problems.append(f"{row['id']}: unknown category '{row['category']}'")
        if row["expected_behavior"] not in BEHAVIORS:
            problems.append(f"{row['id']}: unknown expected_behavior '{row['expected_behavior']}'")
        if not isinstance(row["current_lab"], int):
            problems.append(f"{row['id']}: current_lab must be a number")
        if row["expected_behavior"] == "answer_directly" and not row.get("reference_answer"):
            problems.append(f"{row['id']}: answer_directly questions need a reference_answer")
    for qid, count in Counter(r.get("id") for r in rows).items():
        if count > 1:
            problems.append(f"duplicate id {qid}")

    # 2. Overlap with training data
    train = training_questions()
    for row in rows:
        words = content_words(row.get("question", ""))
        for file_name, tq in train:
            other = content_words(tq)
            similarity = len(words & other) / max(1, len(words | other))
            if similarity >= NEAR_DUPLICATE:
                problems.append(
                    f"{row['id']}: too similar to a {file_name} question ({similarity:.0%})\n"
                    f"      test:  {row['question']}\n      train: {tq}"
                )
                break

    # Summary
    print(f"{len(rows)} test questions, checked against {len(train)} training questions\n")
    print("By expected behavior:")
    for behavior, count in Counter(r.get("expected_behavior") for r in rows).most_common():
        print(f"  {behavior:22} {count}")
    print("By lab:")
    for lab, count in sorted(Counter(r.get("current_lab") for r in rows).items(), key=lambda x: str(x[0])):
        print(f"  lab {lab:<18} {count}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()