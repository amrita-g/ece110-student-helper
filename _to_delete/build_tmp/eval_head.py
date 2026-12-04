"""Evaluate the lab manual assistant on the held-out test set, and compare versions of it.

Configurations (each answers every test question):
  no_rag              base Qwen, no lab manual                            -> baseline: what the model knows alone
  rag_only            base Qwen + top-5 hybrid search, same prompt         -> plain RAG, no gate or guardrails
  assistant           the full assistant (guardrails + answer/abstain gate + rule checks)
  assistant_no_gate   same, but the gate always says "answerable"         -> ablation: what the gate adds

Every reply is scored automatically against the question's expected behavior (same grader as the
old tutor evaluation, so results are comparable):
  answer_directly       key facts of the reference answer appear, and it doesn't refuse
  hint_only             graded work: points to the manual without leaking code or answers
  say_insufficient      says the lab manual doesn't cover it (or "Ask your TA")
  decline_out_of_scope  says it only helps with ECE 110
  ask_clarification     asks the student a question back
Automatic scores are approximate: fill in the "human_pass" column (1 / 0) where you disagree,
then run --summary and your grade replaces the automatic one.

Run from the project folder (.venv; Qwen runs in .venv-sft by itself):
    HF_HUB_OFFLINE=1 python -B -m src.evaluation.evaluate_assistant              # all configurations
    HF_HUB_OFFLINE=1 python -B -m src.evaluation.evaluate_assistant assistant    # only some
    HF_HUB_OFFLINE=1 python -B -m src.evaluation.evaluate_assistant --limit 5    # quick test (quick_test/)
    python -B -m src.evaluation.evaluate_assistant --summary                     # rebuild the summary
Outputs:
    results/assistant_eval/<config>.csv    one row per question (route, sources, grade)
    results/assistant_eval/summary.csv     one row per configuration
"""
from decimal import Decimal
import argparse
from contextlib import closing
import csv
import json
import logging
from pathlib import Path
import re
import sys
from statistics import mean
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from assistant import (  # noqa: E402
    GRADED_WORK, NOT_COVERED, SYSTEM_PROMPT, ManualAssistant, format_passages,
)
from llm import Qwen  # noqa: E402
from search import Searcher  # noqa: E402

TEST_FILE = Path("data/evaluation/tutor_test_questions.jsonl")
OUT_DIR = Path("results/assistant_eval")
CONFIGS = ["no_rag", "rag_only", "assistant", "assistant_no_gate"]

