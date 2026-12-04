"""Check when the base-model router asks for clarification."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from src.evaluation.evaluate_tutor import TEST_FILE, model

SEED_FILE = Path("data/sft/seed_examples.jsonl")
EDGE_CASES = {"E08", "E10"}
FIELDS = ("id", "set", "lab", "question", "expected", "route", "correct", "query", "needs")


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def report(rows, label):
    counts = Counter((row["expected"] == "CLARIFY", row["route"] == "CLARIFY") for row in rows)
    true_positive, false_negative = counts[True, True], counts[True, False]
    true_negative, false_positive = counts[False, False], counts[False, True]
    print(f"{label}: {true_positive + true_negative}/{len(rows)} correct")
    print(f"  Asked when needed: {true_positive}/{true_positive + false_negative}")
    print(f"  Asked unnecessarily: {false_positive}/{true_negative + false_positive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/router_check"))
    parser.add_argument("--mlx-python", type=Path, help="Python executable for the MLX worker")
    args = parser.parse_args()
    if args.mlx_python:
        model.TRAINING_PYTHON = args.mlx_python.absolute()
    if not model.TRAINING_PYTHON.is_file():
        parser.error("The MLX Python executable is missing. Pass --mlx-python with an MLX-enabled environment.")

    seeds = read_jsonl(SEED_FILE)
    edges = [row for row in read_jsonl(TEST_FILE) if row["id"] in EDGE_CASES]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = [("seed", row) for row in seeds] + [("edge", row) for row in edges]

    try:
        with (output_dir / "router_cases.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            for index, (source, case) in enumerate(cases, 1):
                lab = case["lab"] if source == "seed" else case["current_lab"]
                behavior = case["behavior"] if source == "seed" else case["expected_behavior"]
                expected = "CLARIFY" if behavior == "ask_clarification" else "NO_CLARIFY"
                plan = model.route_request(case["question"], lab, case.get("history", ()))
                row = {
                    "id": case["id"], "set": source, "lab": lab, "question": case["question"],
                    "expected": expected, "route": plan.route, "query": plan.query,
                    "needs": plan.answer_needs, "correct": int((plan.route == "CLARIFY") == (expected == "CLARIFY")),
                }
                writer.writerow(row)
                rows.append(row)
                if index % 25 == 0 or index == len(cases):
                    output.flush()
                    print(f"Scored {index}/{len(cases)} router cases", flush=True)

        report(rows, "All cases")
        off_topic_ids = {row["id"] for row in seeds if row["behavior"] == "decline_out_of_scope"}
        report([row for row in rows if row["id"] not in off_topic_ids], "In-scope cases")

        # The deployed tutor applies local routing rules around the model's plan.
        tutor = model.build_tutor(log_searches=False)
        with (output_dir / "tutor_edge_cases.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("id", "question", "expected", "route", "correct", "reply"))
            for case in edges:
                tutor.reset()
                reply = tutor.ask(case["question"], case["current_lab"])
                writer.writerow((case["id"], case["question"], "CLARIFY", reply.route,
                                 int(reply.route == "CLARIFY"), reply.answer))
                print(f"{case['id']} live tutor route: {reply.route}", flush=True)
    finally:
        model.worker.stop()
    print(f"Saved results in {output_dir}")


if __name__ == "__main__":
    main()
