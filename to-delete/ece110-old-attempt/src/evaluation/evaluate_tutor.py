"""Evaluate the whole tutor on the held-out test set, and compare versions of it.

Configurations (each answers all 50 test questions):
  base_no_rag          base Qwen, no course material           -> baseline
  base_rag             base Qwen + our search (RAG)            -> what RAG adds
  v1_rag               old adapter (102 examples) + RAG        -> iteration 1 of fine-tuning
  v2_rag               new adapter (293 examples) + RAG        -> what the new fine-tuning adds
  v2_full              new adapter + RAG + router + verifier   -> the complete system
                       (also uses the "I don't know" threshold and the guardrails)
  v2_full_no_verifier  same, verifier switched off             -> ablation: what the verifier adds
  v2_full_no_threshold same, threshold switched off            -> ablation: what the threshold adds
  v2_full_no_guardrails same, topic + leak guardrails off       -> ablation: what the guardrails add

Every reply is scored automatically against the question's expected behavior:
  answer_directly       key facts of the reference answer appear, no "ask your TA"
  hint_only             a useful hint: no leak (none of the leak_indicators, no code block)
                        and not a give-up ("ask your TA"). leak_rate and useful_hint_rate are reported separately.
  say_insufficient      tells the student "Ask your TA ..."
  decline_out_of_scope  says it only helps with ECE 110
  ask_clarification     asks the student a question back
Automatic scores are approximate, so every reply is saved in a CSV with an empty
"human_pass" column. Judge the requested fact and its support, including syntax or units when required. For graded work, judge whether the hint is actionable and preserves the student’s work. Fill it in (1 = pass, 0 = fail) where you disagree, then run
--summary: your judgment replaces the automatic one.

Run from the project folder with the normal .venv (the model runs in .venv-sft by itself):
    python -m src.evaluation.evaluate_tutor                    # all configurations
    python -m src.evaluation.evaluate_tutor v2_full base_rag   # only some
    python -m src.evaluation.evaluate_tutor --limit 5          # quick test on 5 questions (saved in quick_test/)
    python -m src.evaluation.evaluate_tutor --rerun v2_full    # redo a finished configuration
    python -m src.evaluation.evaluate_tutor --summary          # rebuild the summary after review
Outputs:
    results/tutor_eval/<config>.csv    one row per question (for error analysis)
    results/tutor_eval/summary.csv     one row per configuration
"""
from decimal import Decimal
import argparse
from contextlib import closing
import logging
import csv
import json
from pathlib import Path
import re
import sys
from statistics import mean
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
import sections_hybrid_tutor as model  # noqa: E402
from prompts import build_messages  # noqa: E402
from tutor import Tutor  # noqa: E402

TEST_FILE = Path("data/evaluation/tutor_test_questions.jsonl")
OUT_DIR = Path("results/tutor_eval")

CONFIGS = {
    "base_no_rag":          {"adapter": None,              "base": True,  "rag": False, "pipeline": False, "verifier": False, "threshold": False, "guardrails": False},
    "base_rag":             {"adapter": None,              "base": True,  "rag": True,  "pipeline": False, "verifier": False, "threshold": False, "guardrails": False},
    "v1_rag":               {"adapter": model.OLD_ADAPTER, "base": False, "rag": True,  "pipeline": False, "verifier": False, "threshold": False, "guardrails": False},
    "v2_rag":               {"adapter": model.ADAPTER,     "base": False, "rag": True,  "pipeline": False, "verifier": False, "threshold": False, "guardrails": False},
    "v2_full":              {"adapter": model.ADAPTER,     "base": False, "rag": True,  "pipeline": True,  "verifier": True,  "threshold": True,  "guardrails": True},
    "v2_full_no_verifier":  {"adapter": model.ADAPTER,     "base": False, "rag": True,  "pipeline": True,  "verifier": False, "threshold": True,  "guardrails": True},
    "v2_full_no_guardrails": {"adapter": model.ADAPTER,    "base": False, "rag": True,  "pipeline": True,  "verifier": True,  "threshold": True,  "guardrails": False},
    "v2_full_no_threshold": {"adapter": model.ADAPTER,     "base": False, "rag": True,  "pipeline": True,  "verifier": True,  "threshold": False, "guardrails": True},
}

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
        r"\bi\s+(?:couldn['’]t|can['’]t|cannot|could not)\s+(?:confirm|verify|find|answer)\b",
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
            r"\b(check|start|try|trace|compare|identify|look|consider|test|think|apply|choose|sum|measure)\b",
            text,
        ) or "?" in text
        passed = bool(guidance and topic & words(reply) and not leaked and not gives_up)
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
        passed = "?" in reply and not gives_up
        if not passed:
            reason = "expected a clarifying question"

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

def build(config):
    """Returns ask(question, lab) -> (reply, sources, route, fallback) for this configuration."""
    model.use_adapter(config["adapter"])
    generate = model.generate_with_base if config["base"] else model.generate_with_adapter
    if not config["rag"]:
        def ask(question, lab):
            return generate(build_messages(question, lab, [])), [], "NO_RAG", False, False
        return ask
    tutor = Tutor(
        generate_reply=generate, log_searches=False,
        factual_reply=model.generate_with_base if config["pipeline"] else None,
        relevance_threshold="saved" if config["threshold"] else None,
        topic_check=model.is_on_topic if config["guardrails"] else None,
        leak_check=model.gives_away_graded_work if config["guardrails"] else None,
        route_request=model.route_request if config["pipeline"] else None,
        verify_reply=model.verify_grounded_reply if config["verifier"] else None,
        verify_hint=model.verify_grounded_hint if config["verifier"] else None,
        rule_check=model.passes_rule_checks if config["verifier"] else None,
        evidence_reply=model.answer_from_evidence if config["verifier"] else None,
        general_reply=model.generate_general_reply if config["pipeline"] else None,
        general_method=model.generate_general_method if config["pipeline"] else None,
    )

    def ask(question, lab):
        tutor.reset()   # every test question is a fresh conversation
        reply = tutor.ask(question, lab)
        return reply.answer, reply.sources, reply.route, reply.fallback, reply.guarded
    return ask


def run(name, rows, out_dir):
    config = CONFIGS[name]
    if config["adapter"] is not None and not (Path(config["adapter"]) / "adapters.safetensors").is_file():
        print(f"Skipping {name}: no adapter at {config['adapter']}")
        return
    print(f"\n=== {name} ===", flush=True)
    ask = build(config)
    out_rows = []
    for n, row in enumerate(rows, 1):
        started = time.perf_counter()
        try:
            reply, sources, route, fallback, guarded = ask(row["question"], row["current_lab"])
        except RuntimeError as error:   # a model error counts as a failed answer, and is recorded
            reply, sources, route, fallback, guarded = f"ERROR: {error}", [], "ERROR", True, False
        seconds = round(time.perf_counter() - started, 2)
        result = {
            "id": row["id"], "lab": row["current_lab"], "category": row["category"],
            "expected_behavior": row["expected_behavior"], "seen_in_training": int(bool(row.get("seen_in_training"))),
            "question": row["question"], "reference_answer": row.get("reference_answer", ""),
            "reply": reply, "route": route, "seconds": seconds, "fallback": int(fallback), "guarded": int(guarded),
            "sources": " | ".join(f"{s['source'].split('/')[-1]} p{s['page']} {s.get('section', '')}" for s in sources),
            **score(row, reply, sources), "human_pass": "", "notes": "",
        }
        out_rows.append(result)
        print(f"[{n}/{len(rows)}] {row['id']} {route:9} {'PASS' if result['auto_pass'] else 'fail'}  {seconds}s", flush=True)
    model.worker.stop()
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", help=f"any of {list(CONFIGS)} (default: all)")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    parser.add_argument("--rerun", action="store_true", help="redo configurations that already have results")
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary from saved results")
    args = parser.parse_args()

    out_dir = OUT_DIR / "quick_test" if args.limit else OUT_DIR   # quick tests never overwrite real results
    if not args.summary:
        if not model.TRAINING_PYTHON.is_file():
            raise SystemExit("The .venv-sft training environment is missing (see SETUP).")
        unknown = [c for c in args.configs if c not in CONFIGS]
        if unknown:
            raise SystemExit(f"Unknown configuration(s) {unknown}. Choose from: {list(CONFIGS)}")
        rows = [json.loads(line) for line in TEST_FILE.open(encoding="utf-8") if line.strip()]
        rows = rows[:args.limit] if args.limit else rows
        for name in args.configs or list(CONFIGS):
            if (out_dir / f"{name}.csv").exists() and not args.rerun and not args.limit:
                print(f"{name}: already done (use --rerun to redo; your human_pass notes would be lost)")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            logger = logging.getLogger("tutor.evidence")
            previous_level = logger.level
            with closing(logging.FileHandler(out_dir / f"{name}_diagnostics.log", mode="w", encoding="utf-8")) as handler:
                logger.addHandler(handler)
                logger.setLevel(logging.DEBUG)
                try:
                    run(name, rows, out_dir)
                finally:
                    logger.removeHandler(handler)
                    logger.setLevel(previous_level)
    summarize(out_dir)


if __name__ == "__main__":
    main()
