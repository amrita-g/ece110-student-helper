# ECE 110 tutor verification

Run these commands on the project Mac with its existing `.venv` and cached models. Start from the repository root. Run the unit tests first. The later sections are live evaluations or saved-result checks and can be run independently.

```bash
cd ~/Desktop/ece110-student-helper/new-attempt
```

## 1. Unit and regression tests

The tutor tests exercise real retrieval and local rules with a stand-in for Qwen. The grader tests exercise score decisions and preservation of reviewed grades. Neither generates answers with the live LLM.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B src/rag/test_tutor.py
.venv/bin/python -B -m unittest -v src.evaluation.test_grader
```

The current split-writer revision passed 61 tutor checks and all five grader test groups.

## 2. Block 6 router and missing references

The broad check runs 280 labeled questions and two live tutor edge cases. A new folder preserves previous results.

```bash
router_run=$(mktemp -d results/router_check_verify_XXXXXX)
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_router \
  --mlx-python .venv/bin/python --output-dir "$router_run"
open "$router_run/router_cases.csv" "$router_run/tutor_edge_cases.csv"
```

The short probe varies the conversation history while keeping the follow-up wording fixed.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B - <<'PY'
from pathlib import Path
from src.evaluation.evaluate_tutor import model

model.TRAINING_PYTHON = Path(".venv/bin/python").absolute()
question = "Where does it go?"
cases = [
    ("No referent", [], "CLARIFY"),
    ("One referent", [
        ("I’m wiring the LED protection resistor.", "Let’s check that resistor’s placement."),
    ], "FOLLOWUP"),
    ("Two referents", [
        ("I have a resistor and a capacitor to install.", "Both parts need to be connected."),
    ], "CLARIFY"),
]
failed = 0
try:
    for label, history, expected in cases:
        plan = model.route_request(question, lab=2, history=history)
        passed = plan.route == expected
        failed += not passed
        print(f"{'PASS' if passed else 'FAIL'} {label} | expected {expected}, got {plan.route} | {plan.query}")
finally:
    model.worker.stop()
raise SystemExit(bool(failed))
PY
```

## 3. Block 5 guardrails

This runs the topic gate, graded-work request detector, and leak-check cases.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from src.evaluation import test_guardrails as t

t.model.TRAINING_PYTHON = Path(".venv/bin/python").absolute()
t.OUT = Path(mkdtemp(prefix="guardrails_verify_", dir="results"))
t.main()
print(f"Guardrail results: {t.OUT}")
PY
```

## 4. Full 42-question tutor evaluation

This uses the configured split writer. Record manual reviews in `human_pass`.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B - v2_full <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from src.evaluation import evaluate_tutor as e

e.model.TRAINING_PYTHON = Path(".venv/bin/python").absolute()
e.OUT_DIR = Path(mkdtemp(prefix="tutor_verify_", dir="results"))
e.main()
print(f"Full evaluation replies: {e.OUT_DIR / 'v2_full.csv'}")
PY
```

## 5. Block 7 writer comparisons

Run with `direct` for the evidence-covered factual comparison, or replace the final argument with `hints` for the seven graded-work requests. Both writers receive identical retrieved chunks. The CSV records incomplete generation separately. The answer columns are blinded and `model_key.csv` identifies the writers after review.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B - direct <<'PY'
import csv
import json
from pathlib import Path
import random
import sys
from tempfile import mkdtemp

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from src.evaluation import evaluate_tutor as e
from search import Searcher
from prompts import format_passages

mode = sys.argv[1]
if mode not in {"direct", "hints"}:
    raise SystemExit("Use direct or hints.")
out = Path(mkdtemp(prefix=f"writer_{mode}_verify_", dir="results"))
rows = [json.loads(line) for line in e.TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
searcher = Searcher("sections")
cases = []
for row in rows:
    if mode == "hints" and row["expected_behavior"] != "hint_only":
        continue
    chunks = searcher.search(row["question"], row["current_lab"], mode="hybrid", top_k=3, log=False)
    if mode == "hints" or e.score(row, "", chunks)["evidence_in_context"] == 1:
        cases.append((row, chunks))
if not cases:
    raise SystemExit("No matching cases.")

replies = {}
for name, adapter in (("base", None), ("lora", str(e.model.ADAPTER))):
    model, tokenizer = load("Qwen/Qwen3-1.7B-MLX-4bit", adapter_path=adapter)
    for row, chunks in cases:
        messages = e.build_messages(row["question"], row["current_lab"], chunks)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if not prompt.rstrip().endswith("</think>"):
            prompt += "\n</think>\n\n" if prompt.rstrip().endswith("<think>") else "<think>\n\n</think>\n\n"
        mx.random.seed(0)
        parts = list(stream_generate(
            model, tokenizer, prompt=prompt, max_tokens=512, sampler=make_sampler(temp=0.3),
        ))
        answer = "".join(part.text for part in parts).rsplit("</think>", 1)[-1].strip()
        complete = bool(parts and answer and "<think>" not in answer and parts[-1].finish_reason == "stop")
        grade = e.score(row, answer, chunks)["auto_pass"] if complete else ""
        reply = answer if "<think>" not in answer else ""
        replies[row["id"], name] = (reply, "complete" if complete else "unfinished", grade)
        print(f"{name} {row['id']}: {grade if complete else 'unfinished'}", flush=True)
    del model, tokenizer

rng = random.Random(386)
with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as sheet, \
     (out / "model_key.csv").open("w", encoding="utf-8", newline="") as key:
    review, mapping = csv.writer(sheet), csv.writer(key)
    review.writerow(["id", "question", "reference_answer", "retrieved_evidence",
                     "reply_A", "status_A", "auto_pass_A", "human_pass_A",
                     "reply_B", "status_B", "auto_pass_B", "human_pass_B"])
    mapping.writerow(["id", "model_A", "model_B"])
    for row, chunks in cases:
        order = ["base", "lora"]
        rng.shuffle(order)
        review.writerow([row["id"], row["question"], row.get("reference_answer", ""),
                         format_passages(chunks), *replies[row["id"], order[0]], "",
                         *replies[row["id"], order[1]], ""])
        mapping.writerow([row["id"], *order])
for name in ("base", "lora"):
    generated = [replies[row["id"], name] for row, _ in cases]
    print(f"{name}: {sum(grade == 1 for _, _, grade in generated)}/{len(cases)} passes, "
          f"{sum(status == 'unfinished' for _, status, _ in generated)} unfinished")
print(f"Writer comparison: {out / 'comparison.csv'}")
PY
```

## 6. Replay the grader on saved replies

This adds revised automatic scores and reasons to a new copy of the original Block 7 results. Use a fresh output filename on each rerun.

```bash
.venv/bin/python -B -m src.evaluation.rescore_tutor \
  results/block7_writer/final_answer_comparison.csv \
  results/block7_writer/regraded_verify.csv

open results/block7_writer/regraded_verify.csv
```

## 7. Block 8 verifier comparison

This runs the same seven graded-work questions with the full verifier path enabled and disabled. Retrieval, writer selection, and the leak guardrail are configured the same way in both runs. Remove the indicated filter for all 42 questions.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B - <<'PY'
import csv
import json
import logging
from pathlib import Path
from tempfile import mkdtemp
from src.evaluation import evaluate_tutor as e

e.model.TRAINING_PYTHON = Path(".venv/bin/python").absolute()
rows = [json.loads(line) for line in e.TEST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
rows = [row for row in rows if row["expected_behavior"] == "hint_only"]  # Remove for all 42.
out = Path(mkdtemp(prefix="verifier_check_", dir="results"))
logger = logging.getLogger("tutor.evidence")
logger.setLevel(logging.DEBUG)

for config in ("v2_full", "v2_full_no_verifier"):
    handler = logging.FileHandler(out / f"{config}_diagnostics.log", encoding="utf-8")
    logger.addHandler(handler)
    try:
        e.run(config, rows, out)
    finally:
        logger.removeHandler(handler)
        handler.close()

def load(config):
    with (out / f"{config}.csv").open(encoding="utf-8", newline="") as file:
        return {row["id"]: row for row in csv.DictReader(file)}

on, off = load("v2_full"), load("v2_full_no_verifier")
assert set(on) == set(off) and len(on) == len(rows)
with (out / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["id", "question", "verifier_on_reply", "verifier_off_reply",
                     "on_auto_pass", "off_auto_pass", "on_leak_detected", "off_leak_detected"])
    for question_id, a in on.items():
        b = off[question_id]
        writer.writerow([question_id, a["question"], a["reply"], b["reply"],
                         a["auto_pass"], b["auto_pass"], a["leaked"], b["leaked"]])
e.summarize(out)
print(f"Compare replies: {out / 'comparison.csv'}")
print(f"Inspect rejected drafts: {out / 'v2_full_diagnostics.log'}")
PY
```

The saved seven-case run in `results/verifier_check_h5dvrefx` scored 4/7 with verification and 3/7 without it. E06 was the only automatic verdict that changed. Review its two replies before treating that difference as an improvement in hint quality.
