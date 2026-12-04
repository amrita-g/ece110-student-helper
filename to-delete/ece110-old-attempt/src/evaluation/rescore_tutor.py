"""Apply the current grader to saved replies and write a new comparison CSV."""
import argparse
import csv
import json
from pathlib import Path

from src.evaluation.evaluate_tutor import TEST_FILE, grade_reply


def rescore(input_path, output_path, questions):
    with input_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        rows = list(reader)

    if "reply" in fields:
        writers = ("",)
    elif {"base_reply", "lora_reply"} <= set(fields):
        writers = ("base_", "lora_")
    else:
        raise ValueError("Expected a tutor results CSV or a base/LoRA comparison CSV.")

    if not rows or not {"id", "question"} <= set(fields):
        raise ValueError("The input CSV must include question IDs and question text.")

    added_fields = [prefix + name for prefix in writers for name in ("regraded_auto_pass", "regrade_reason")]
    if set(added_fields) & set(fields):
        raise ValueError("Use the original results CSV as input.")
    totals = {prefix: 0 for prefix in writers}
    unfinished = {prefix: 0 for prefix in writers}
    for row in rows:
        gold = questions.get(row["id"])
        if not gold or gold["question"] != row["question"]:
            raise ValueError(f"Question {row['id']} differs from the current answer key.")
        for prefix in writers:
            result = grade_reply(gold, row[prefix + "reply"])
            if row.get(prefix + "status") == "unfinished":
                result = {"auto_pass": "", "grade_reason": "unfinished generation"}
                unfinished[prefix] += 1
            row[prefix + "regraded_auto_pass"] = result["auto_pass"]
            row[prefix + "regrade_reason"] = result["grade_reason"]
            totals[prefix] += result["auto_pass"] == 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=[*fields, *added_fields])
        writer.writeheader()
        writer.writerows(rows)
    for prefix in writers:
        print(f"{prefix.rstrip('_') or 'tutor'}: {totals[prefix]}/{len(rows)} passed, {unfinished[prefix]} unfinished")
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    questions = {row["id"]: row for row in (
        json.loads(line) for line in TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()
    )}
    try:
        rescore(args.input, args.output, questions)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
