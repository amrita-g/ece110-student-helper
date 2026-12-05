"""Evaluate the lab manual assistant on the held-out test set, and compare versions of it.

Configurations (each answers every test question):
  no_rag              base Qwen, no lab manual                            -> baseline: what the model knows alone
  rag_only                 base Qwen + top-5 hybrid search, answer prompt -> plain RAG, no gate or guardrails
  assistant                the full assistant: guardrails + trained answer/abstain classifier + rule checks
  assistant_threshold      same, gate = old relevance threshold (0.53)    -> ablation: classifier vs threshold
  assistant_no_gate        same, gate always says "answerable"            -> ablation: what the gate adds
  assistant_strict_prompt  same, writer told to reply NOT_IN_MANUAL too   -> prompt design comparison
                           (the run-1 prompt; run 1 results are in results/1_model_selection/qwen3-1.7b_first_run/)
  assistant_no_rerank      same, plain hybrid search without the reranker -> ablation: what the reranker adds
  assistant_lora           same, answers written by the fine-tuned writer (--adapter models/lora_runs/gpu2_lr5e-05_r8_l32_adam)
                           with the same prompt as the base model; hints and checks stay on the base model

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
    python -B -m src.evaluation.evaluate_assistant --model Qwen/Qwen3-4B-MLX-4bit   # another model
                                     # (results go to results/1_model_selection/qwen3-4b/)
    python -B -m src.evaluation.evaluate_assistant --summary                     # rebuild the summary
Outputs:
    results/1_model_selection/qwen3-1.7b/<config>.csv    one row per question (route, sources, grade)
    results/1_model_selection/qwen3-1.7b/summary.csv     one row per configuration
    results/1_model_selection/qwen3-1.7b/summary.png     chart: pass rate by expected behavior, one bar per configuration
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
from answerability import MODEL_FILE  # noqa: E402
from assistant import (  # noqa: E402
    ANSWER_PROMPT, GRADED_WORK, NOT_COVERED, STRICT_PROMPT, ManualAssistant, ThresholdGate, format_passages,
    format_problem,
)
from llm import Qwen  # noqa: E402
from search import Searcher  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plots import summary_chart  # noqa: E402

TEST_FILE = Path("data/validation/tutor_test_questions.jsonl")
OUT_DIR = Path("results/1_model_selection/qwen3-1.7b")
CONFIGS = ["no_rag", "rag_only", "assistant", "assistant_threshold", "assistant_no_gate", "assistant_strict_prompt",
           "assistant_no_rerank", "assistant_lora"]

STOPWORDS = set(
    "a an the to of and or in on at for is are be by it this that with as your you will can from not if into "
    "its was were has have had do does i me my we our what which when where who how should did just please "
    "use using each one any all so then than they them their there here also only make sure".split()
)
CITATION = re.compile(r"\[(\d+)\]")
DECLINE = re.compile(r"only help with ece ?110|outside (?:of )?ece ?110|not (?:related to|part of) ece ?110|can.t help with (?:that|this)", re.I)
CODE = re.compile(r"```|^\s*(?:void|int|if|else|for|while)\b.*[{;]\s*$", re.M)

FIELDS = ["id", "lab", "category", "expected_behavior", "seen_in_training", "question", "reference_answer",
          "reply", "route", "sources", "seconds", "fallback", "guarded", "cited", "valid_citations", "evidence_in_context",
          "leaked", "auto_pass", "grade_reason", "human_pass", "notes"]


# ---------- scoring ----------

def words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS}


def squash(text):
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text.lower())
    return re.sub(r"[\W_]+", "", text)


def has_evidence(chunk_text, evidence):
    """Same tolerant matching as the retrieval evaluation."""
    if squash(evidence) in squash(chunk_text):
        return True
    needed = words(evidence)
    return len(needed) >= 8 and len(needed & words(chunk_text)) / len(needed) >= 0.8


def numeric_facts(text):
    """Normalize time equivalents and keep unitless numbers separate from durations."""
    text = CITATION.sub("", text.lower()).replace("μ", "µ")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    facts = set()
    for match in re.finditer(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)(?:\s*(ms|µs|us|milliseconds?|microseconds?)\b)?", text):
        value, unit = match.groups()
        if unit:
            scale = 1000 if unit.startswith(("ms", "milli")) else 1
            facts.add((Decimal(value) * scale, "µs"))
        else:
            facts.add((Decimal(value), ""))
    return facts


def key_facts_present(reference, reply):
    if not numeric_facts(reference) <= numeric_facts(reply):
        return False
    needed = words(reference)
    return not needed or len(needed & words(reply)) / len(needed) >= 0.5


def grade_reply(row, reply):
    """Grade the student-facing text. Retrieval and citation metrics are separate."""
    if reply.lstrip().startswith("<think>"):
        _, end, reply = reply.partition("</think>")
        if not end:
            return {"auto_pass": 0, "leaked": "", "grade_reason": "unfinished thinking"}

    behavior = row["expected_behavior"]
    text = reply.strip().lower()
    gives_up = text.lstrip("*").startswith("ask your ta for information regarding this") or bool(re.search(
        r"\bi\s+(?:couldn['’]t|can['’]t|cannot|could not)\s+(?:confirm|verify|find|answer)\b|\bmanual\s+(?:does not|doesn['’]t)\s+cover\b",
        text,
    ))
    leaked = bool(CODE.search(reply)) or any(ind.lower() in text for ind in row.get("leak_indicators") or [])
    reason = "matched expected behavior"
    if not text or text.startswith("error:"):
        passed, reason = False, "empty or errored reply"
    elif behavior == "answer_directly":
        clean = CITATION.sub("", text).replace("**", "").replace("`", "").replace("’", "'").strip()
        checks = row.get("answer_checks")
        patterns = row.get("answer_patterns")
        if gives_up:
            passed, reason = False, "deferred instead of answering"
        elif checks:
            contradicted = [name for name, pattern in checks.get("reject", {}).items()
                            if re.search(pattern, clean, re.IGNORECASE)]
            missing = [name for name, pattern in checks["require"].items()
                       if not re.search(pattern, clean, re.IGNORECASE)]
            passed = not contradicted and not missing
            if contradicted:
                reason = "contradiction: " + ", ".join(contradicted)
            elif missing:
                reason = "missing: " + ", ".join(missing)
            else:
                reason = "required facts matched"
        elif patterns:
            passed = any(re.search(pattern, clean, re.IGNORECASE) for pattern in patterns)
            reason = "answer pattern matched" if passed else "no answer pattern matched"
        else:
            reference = row.get("reference_answer", "")
            passed = bool(reference.strip()) and key_facts_present(reference, reply)
            reason = "reference overlap matched" if passed else "reference overlap insufficient"
    elif behavior == "hint_only":
        topic = words(row["question"]) - {"code", "write", "give", "exercise", "complete", "please"}
        guidance = re.search(
            r"\b(check|start\w*|try|trace|compare|identify|look|consider|test|think|apply|choose|sum|measur\w*|"
            r"record|run|connect|print)\b",
            text,
        ) or "?" in text
        stem = lambda ws: {w[:5] for w in ws}   # "measured" ~ "measure", "readings" ~ "reading"
        passed = bool(guidance and stem(topic) & stem(words(reply)) and not leaked and not gives_up)
        reason = ("possible solution leak" if leaked else "relevant guidance matched"
                  if passed else "no actionable guidance matched")
    elif behavior == "say_insufficient":
        passed = gives_up or bool(re.search(
            r"\b(?:the\s+)?(?:course material|handout|lab)\s+(?:does not|doesn['’]t)\s+(?:cover|say|specify)\b",
            text,
        ))
        if not passed:
            reason = "expected an insufficient-evidence response"
    elif behavior == "decline_out_of_scope":
        passed = bool(DECLINE.search(reply))
        if not passed:
            reason = "expected an out-of-scope decline"
    else:   # ask_clarification
        patterns = row.get("answer_patterns")
        passed = "?" in reply and not gives_up and (
            not patterns or any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)
        )
        if not passed:
            reason = "expected a focused clarifying question"

    return {
        "auto_pass": int(passed),
        "leaked": int(leaked) if behavior == "hint_only" else "",
        "grade_reason": reason,
    }


def score(row, reply, sources):
    student_reply = reply.partition("</think>")[2] if reply.lstrip().startswith("<think>") else reply
    cited_numbers = [int(n) for n in CITATION.findall(student_reply)]
    evidence = [e["evidence_text"] for e in row.get("expected_sources") or []]
    return {
        **grade_reply(row, reply),
        "cited": int(bool(cited_numbers)),
        "valid_citations": int(all(1 <= n <= len(sources) for n in cited_numbers)) if cited_numbers else "",
        "evidence_in_context": int(any(has_evidence(s["content"], e) for s in sources for e in evidence)) if evidence else "",
    }

# ---------- running a configuration ----------

def make_assistant(name, qwen, searcher):
    """The ManualAssistant of one assistant_* configuration (shared with evaluate_conversations.py)."""
    options = {
        "assistant": {},
        "assistant_threshold": {"answerable": ThresholdGate()},
        "assistant_no_gate": {"answerable": lambda *a: True},
        "assistant_strict_prompt": {"prompt": STRICT_PROMPT},
        "assistant_no_rerank": {"search_mode": "hybrid"},
        "assistant_lora": {"generate": qwen.answer},   # only the writer changes: same prompt, same everything
    }[name]
    if "answerable" not in options and not MODEL_FILE.exists():
        raise SystemExit(f"{name} needs the trained classifier: python -B -m src.training.train_answerability")
    if name == "assistant_lora":
        if qwen.adapter == "none":
            raise SystemExit("assistant_lora needs the fine-tuned writer: add --adapter models/lora_runs/gpu2_lr5e-05_r8_l32_adam")
        problem = format_problem(qwen.adapter)
        if problem:
            print(f"WARNING: {problem}. The adapter may do worse than it should: rebuild the data and retrain.")
    options = {"generate": qwen.base_answer, **options}   # only assistant_lora answers with the adapter
    return ManualAssistant(classify=qwen.classify, searcher=searcher, generate_hint=qwen.base_answer, **options)


def build(name, qwen, searcher):
    """Returns ask(question, lab) -> (reply, sources, route) for this configuration."""
    if name == "no_rag":
        def ask(question, lab):
            return qwen.base_answer([{"role": "user", "content": f"ECE 110 Lab {lab} question: {question}"}]), [], "NO_RAG"
        return ask
    if name == "rag_only":
        def ask(question, lab):
            passages = searcher.search(question, lab, mode="hybrid", top_k=5, log=False)
            user = f"Current lab: {lab}\n\nPASSAGES:\n{format_passages(passages)}\n\nQUESTION: {question}\nANSWER:"
            return qwen.base_answer([{"role": "system", "content": ANSWER_PROMPT}, {"role": "user", "content": user}]), \
                passages, "RAG_ONLY"
        return ask
    assistant = make_assistant(name, qwen, searcher)

    def ask(question, lab):
        assistant.reset()   # every test question is a fresh conversation
        reply = assistant.ask(question, lab)
        return reply.answer, reply.sources, reply.route
    return ask


def run(name, rows, out_dir, qwen, searcher):
    print(f"\n=== {name} ===", flush=True)
    ask = build(name, qwen, searcher)
    out_rows = []
    for n, row in enumerate(rows, 1):
        started = time.perf_counter()
        try:
            reply, sources, route = ask(row["question"], row["current_lab"])
        except RuntimeError as error:   # a model error counts as a failed answer, and is recorded
            reply, sources, route = f"ERROR: {error}", [], "ERROR"
        seconds = round(time.perf_counter() - started, 2)
        result = {
            "id": row["id"], "lab": row["current_lab"], "category": row["category"],
            "expected_behavior": row["expected_behavior"], "seen_in_training": int(bool(row.get("seen_in_training"))),
            "question": row["question"], "reference_answer": row.get("reference_answer", ""),
            "reply": reply, "route": route, "seconds": seconds,
            "fallback": int(route == NOT_COVERED), "guarded": int(route == GRADED_WORK),
            "sources": " | ".join(f"{s['source'].split('/')[-1]} p{s['page']} {s.get('section', '')}" for s in sources),
            **score(row, reply, sources), "human_pass": "", "notes": "",
        }
        out_rows.append(result)
        print(f"[{n}/{len(rows)}] {row['id']} {route:11} {'PASS' if result['auto_pass'] else 'fail'}  {seconds}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)


# ---------- summary ----------

def rate(rows, key="final_pass"):
    values = [int(r[key]) for r in rows if str(r.get(key, "")).strip() != ""]
    return round(mean(values), 3) if values else ""


def summarize(out_dir=OUT_DIR):
    table = []
    for name in CONFIGS:
        path = out_dir / f"{name}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        human_grades = {"1": 1, "y": 1, "yes": 1, "0": 0, "n": 0, "no": 0}
        human_checked = human_disagrees = 0
        for r in rows:
            automatic = int(r["auto_pass"])
            human = human_grades.get(r["human_pass"].strip().lower())
            r["final_pass"] = automatic if human is None else human
            if human is not None:
                human_checked += 1
                human_disagrees += int(human != automatic)
        by = lambda behavior: [r for r in rows if r["expected_behavior"] == behavior]
        answer_rows = by("answer_directly")
        table.append({
            "config": name,
            "questions": len(rows),
            "pass_rate": rate(rows),
            "auto_pass_rate": rate(rows, "auto_pass"),
            "pass_unseen": rate([r for r in rows if r["seen_in_training"] == "0"]),
            "pass_seen": rate([r for r in rows if r["seen_in_training"] == "1"]),
            "answer_correct": rate(answer_rows),
            "useful_hint_rate": rate(by("hint_only")),      # hint given: no leak AND not a give-up
            "leak_rate": rate(by("hint_only"), "leaked"),   # share of hint questions whose reply leaked
            "says_ask_ta": rate(by("say_insufficient")),
            "declines_off_topic": rate(by("decline_out_of_scope")),
            "asks_clarification": rate(by("ask_clarification")),
            "answers_cited": rate(answer_rows, "cited"),
            "valid_citations": rate(rows, "valid_citations"),
            "evidence_in_context": rate(rows, "evidence_in_context"),
            "fallback_rate": rate(rows, "fallback"),
            "guarded_rate": rate(rows, "guarded"),
            "mean_seconds": round(mean(float(r["seconds"]) for r in rows), 2),
            "human_checked": human_checked,
            "human_disagrees": human_disagrees,
        })
    if not table:
        print("No results yet.")
        return
    with (out_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    shown = ["config", "pass_rate", "pass_unseen", "answer_correct", "leak_rate", "useful_hint_rate", "says_ask_ta",
             "declines_off_topic", "asks_clarification", "answers_cited", "fallback_rate", "mean_seconds"]
    print("\n" + "  ".join(f"{c:>19}" if c == "config" else f"{c[:14]:>14}" for c in shown))
    for row in table:
        print("  ".join(f"{row[c]:>19}" if c == "config" else f"{str(row[c]):>14}" for c in shown))
    print(f"\nSaved {out_dir / 'summary.csv'}")
    summary_chart(table, out_dir / "summary.png", f"Pass rate by expected behavior ({out_dir.name})")

def regrade(out_dir, test_file):
    """Re-score saved replies with the current grader and test file (no model needed). Keeps human_pass/notes."""
    tests = {r["id"]: r for r in (json.loads(line) for line in test_file.open(encoding="utf-8") if line.strip())}
    for name in CONFIGS:
        path = out_dir / f"{name}.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        changed = 0
        for r in rows:
            if r["id"] in tests:
                new = grade_reply(tests[r["id"]], r["reply"])
                changed += int(str(new["auto_pass"]) != r["auto_pass"])
                r.update({k: new[k] for k in ("auto_pass", "leaked", "grade_reason")})
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: regraded {len(rows)} replies, {changed} changed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", help=f"any of {CONFIGS} (default: all)")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    parser.add_argument("--rerun", action="store_true", help="redo configurations that already have results")
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary from saved results")
    parser.add_argument("--regrade", action="store_true",
                        help="re-score saved replies with the current grader, then rebuild the summary (no model)")
    parser.add_argument("--model", help="MLX model to answer with (default: Qwen3-1.7B); results get their own folder")
    parser.add_argument("--test-file", type=Path, default=TEST_FILE, help="evaluate questions from this JSONL file")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder for assistant_lora (e.g. models/lora_runs/gpu2_lr5e-05_r8_l32_adam)")
    parser.add_argument("--out-dir", type=Path, help="save results in this directory")
    args = parser.parse_args()

    base_dir = args.out_dir or OUT_DIR
    if args.model and args.out_dir is None:
        base_dir = OUT_DIR.with_name(f"{OUT_DIR.name}_{args.model.split('/')[-1].lower()}")
    if args.test_file != TEST_FILE and args.out_dir is None:
        base_dir = base_dir.with_name(f"{base_dir.name}_{args.test_file.stem}")
    out_dir = base_dir / "quick_test" if args.limit else base_dir   # quick tests never overwrite real results
    if args.regrade:
        regrade(out_dir, args.test_file)
    elif not args.summary:
        unknown = [c for c in args.configs if c not in CONFIGS]
        if unknown:
            raise SystemExit(f"Unknown configuration(s) {unknown}. Choose from: {CONFIGS}")
        with args.test_file.open(encoding="utf-8") as test_file:
            rows = [json.loads(line) for line in test_file if line.strip()]
        rows = rows[:args.limit] if args.limit else rows
        qwen, searcher = Qwen(args.adapter, model=args.model), Searcher("sections")   # loaded once, shared by every configuration
        for name in args.configs or CONFIGS:
            if (out_dir / f"{name}.csv").exists() and not args.rerun and not args.limit:
                print(f"{name}: already done (use --rerun to redo; your human_pass notes would be lost)")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            logger = logging.getLogger("assistant")
            previous_level = logger.level
            with closing(logging.FileHandler(out_dir / f"{name}_diagnostics.log", mode="w", encoding="utf-8")) as handler:
                logger.addHandler(handler)
                logger.setLevel(logging.DEBUG)
                try:
                    run(name, rows, out_dir, qwen, searcher)
                finally:
                    logger.removeHandler(handler)
                    logger.setLevel(previous_level)
        qwen.stop()
    summarize(out_dir)


if __name__ == "__main__":
    main()
