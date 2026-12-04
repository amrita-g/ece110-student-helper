"""Test the assistant's conversation memory: multi-turn conversations, scored turn by turn.

Each conversation in data/validation/conversation_tests.jsonl is asked in order, in ONE session (memory on),
and every turn is checked twice:
  answer   the same automatic grader as evaluate_assistant.py (expected behavior + answer checks)
  memory   did the assistant use the conversation when it should, and only then?
           expected for role "followup" and "clarification_answer"; not for "first", "new_topic",
           "off_topic" and "graded_work" (a fresh question must not be mixed with the previous one)
A turn passes when both are right.

Run from the project folder (.venv; Qwen runs in .venv-sft by itself):
    HF_HUB_OFFLINE=1 python -B -m src.evaluation.evaluate_conversations                     # base assistant
    HF_HUB_OFFLINE=1 python -B -m src.evaluation.evaluate_conversations assistant_lora --adapter models/lora_runs/gpu2_lr5e-05_r8_l32_adam
    python -B -m src.evaluation.evaluate_conversations --summary          # rebuild summary + charts (no model)
Outputs (results/5_conversation_memory/):
    <config>.csv          one row per turn (reply, route, used_context, memory_ok, auto_pass, human_pass)
    summary.csv           pass rate and memory accuracy by turn role, per configuration
    pass_by_role.png      chart: turn pass rate by role, one bar per configuration
    turns_<config>.png    chart: every conversation turn by turn (pass / wrong answer / memory error)
Fill in human_pass (1 / 0) where you disagree with the automatic answer grade, then run --summary.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from assistant import asks_for_graded_work, is_followup  # noqa: E402
from evaluate_assistant import grade_reply, make_assistant  # noqa: E402
from plots import BAD, GOOD, MUTED, grouped_bars, pyplot  # noqa: E402

TEST_FILE = Path("data/validation/conversation_tests.jsonl")
OUT_DIR = Path("results/5_conversation_memory")
MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
CONFIGS = ["assistant", "assistant_lora"]
USES_CONTEXT = {"followup", "clarification_answer"}
ROLES = ["first", "followup", "clarification_answer", "new_topic", "off_topic", "graded_work"]
ROLE_LABELS = {"first": "First\nquestion", "followup": "Follow-up", "clarification_answer": "Answer to a\nclarifying Q",
               "new_topic": "New topic", "off_topic": "Off-topic\nmid-chat", "graded_work": "Graded work\nmid-chat"}
FIELDS = ["conversation", "turn", "role", "lab", "question", "reply", "route", "used_context", "expected_context",
          "memory_ok", "auto_pass", "grade_reason", "sources", "seconds", "human_pass", "notes"]


def used_context(assistant, question, lab):
    """Whether the assistant will treat this question as part of the conversation (same rule as ask())."""
    turns = assistant.session.history.get(lab, [])
    clarifying = lab in assistant.session.pending_clarification
    return not asks_for_graded_work(question) and (clarifying or is_followup(question, turns))


def run(name, conversations, qwen, searcher, out_dir):
    print(f"\n=== {name} ===", flush=True)
    assistant = make_assistant(name, qwen, searcher)
    rows = []
    for conversation in conversations:
        assistant.reset()
        lab = conversation["lab"]
        for number, turn in enumerate(conversation["turns"], 1):
            context = used_context(assistant, turn["question"], lab)
            started = time.perf_counter()
            try:
                reply = assistant.ask(turn["question"], lab)
                answer, route, sources = reply.answer, reply.route, reply.sources
            except RuntimeError as error:
                answer, route, sources = f"ERROR: {error}", "ERROR", []
            grade = grade_reply({**turn, "reference_answer": ""}, answer)
            expected = turn["role"] in USES_CONTEXT
            rows.append({
                "conversation": conversation["id"], "turn": number, "role": turn["role"], "lab": lab,
                "question": turn["question"], "reply": answer, "route": route,
                "used_context": int(context), "expected_context": int(expected), "memory_ok": int(context == expected),
                "auto_pass": grade["auto_pass"], "grade_reason": grade["grade_reason"],
                "sources": " | ".join(f"{s['source'].split('/')[-1]} {s.get('section', '')}" for s in sources),
                "seconds": round(time.perf_counter() - started, 2), "human_pass": "", "notes": "",
            })
            r = rows[-1]
            print(f"{conversation['id']}.{number} {turn['role']:20} {route:11} answer {'PASS' if r['auto_pass'] else 'fail'}"
                  f"  memory {'ok' if r['memory_ok'] else 'WRONG'}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def final_answer_pass(row):
    human = {"1": 1, "y": 1, "yes": 1, "0": 0, "n": 0, "no": 0}.get(str(row["human_pass"]).strip().lower())
    return int(row["auto_pass"]) if human is None else human


def summarize(out_dir):
    results = {}
    for name in CONFIGS:
        path = out_dir / f"{name}.csv"
        if path.exists():
            with path.open(encoding="utf-8") as file:
                results[name] = list(csv.DictReader(file))
    if not results:
        print("No results yet.")
        return
    table = []
    for name, rows in results.items():
        for row in rows:
            row["answer_ok"] = final_answer_pass(row)
            row["pass"] = int(row["answer_ok"] and int(row["memory_ok"]))
        by_conversation = {}
        for row in rows:
            by_conversation.setdefault(row["conversation"], []).append(row["pass"])
        entry = {"config": name, "turns": len(rows),
                 "turn_pass_rate": round(mean(r["pass"] for r in rows), 3),
                 "answer_ok_rate": round(mean(r["answer_ok"] for r in rows), 3),
                 "memory_ok_rate": round(mean(int(r["memory_ok"]) for r in rows), 3),
                 "conversations_all_passed": f"{sum(all(v) for v in by_conversation.values())}/{len(by_conversation)}"}
        for role in ROLES:
            subset = [r for r in rows if r["role"] == role]
            entry[f"pass_{role}"] = round(mean(r["pass"] for r in subset), 3) if subset else ""
        table.append(entry)
        turn_grid(rows, out_dir / f"turns_{name}.png", name)
    with (out_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for entry in table:
        print(f"{entry['config']:16} turns passed {entry['turn_pass_rate']:.0%}   answers {entry['answer_ok_rate']:.0%}"
              f"   memory {entry['memory_ok_rate']:.0%}   whole conversations {entry['conversations_all_passed']}")
    print(f"Saved {out_dir / 'summary.csv'}")

    roles = [r for r in ROLES if any(e[f"pass_{r}"] != "" for e in table)]
    groups = ["All turns"] + [ROLE_LABELS[r] for r in roles]
    series = {e["config"]: [e["turn_pass_rate"]] + [e[f"pass_{r}"] if e[f"pass_{r}"] != "" else None for r in roles]
              for e in table}
    grouped_bars(out_dir / "pass_by_role.png", "Conversation memory: turns passed, by kind of turn", groups, series,
                 note="A turn passes when the answer is right AND the assistant used the conversation only when it should.")


def turn_grid(rows, path, name):
    """One row per conversation, one cell per turn: pass, wrong answer, or memory error."""
    plt = pyplot()
    if plt is None:
        return
    from matplotlib.patches import Patch
    conversations = list(dict.fromkeys(r["conversation"] for r in rows))
    width = max(int(r["turn"]) for r in rows)
    fig, ax = plt.subplots(figsize=(2.2 + 2.1 * width, 0.5 + 0.42 * len(conversations)))
    for y, conversation in enumerate(conversations):
        for r in (r for r in rows if r["conversation"] == conversation):
            x = int(r["turn"]) - 1
            if r["pass"]:
                color, label = GOOD, "✓ pass"
            elif not int(r["memory_ok"]):
                color, label = BAD, "✗ memory" + ("" if r["answer_ok"] else " + answer")
            else:
                color, label = BAD, "✗ answer"
            ax.add_patch(plt.Rectangle((x + 0.03, y + 0.06), 0.94, 0.88, color=color, alpha=0.18 if r["pass"] else 0.3,
                                       linewidth=0))
            ax.text(x + 0.5, y + 0.5, f"{label}\n{r['role'].replace('_', ' ')}", ha="center", va="center", fontsize=7.5)
    ax.set_xlim(0, width)
    ax.set_ylim(len(conversations), 0)
    ax.set_xticks([i + 0.5 for i in range(width)], [f"Turn {i + 1}" for i in range(width)])
    ax.set_yticks([i + 0.5 for i in range(len(conversations))], conversations)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(f"Conversation memory, turn by turn ({name})", loc="left", fontsize=12)
    ax.legend(handles=[Patch(color=GOOD, alpha=0.3, label="pass"), Patch(color=BAD, alpha=0.3, label="fail")],
              frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0), labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart: {path}")


def main():
    parser = argparse.ArgumentParser(description="Score the assistant on multi-turn conversations.")
    parser.add_argument("configs", nargs="*", default=["assistant"], help=f"any of {CONFIGS}")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder, for assistant_lora")
    parser.add_argument("--file", type=Path, default=TEST_FILE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary and charts")
    args = parser.parse_args()

    if not args.summary:
        unknown = [c for c in args.configs if c not in CONFIGS]
        if unknown:
            raise SystemExit(f"Unknown configuration(s) {unknown}. Choose from: {CONFIGS}")
        from llm import Qwen
        from search import Searcher
        conversations = [json.loads(line) for line in args.file.open(encoding="utf-8") if line.strip()]
        qwen, searcher = Qwen(args.adapter, model=args.model), Searcher("sections")
        try:
            for name in args.configs:
                run(name, conversations, qwen, searcher, args.out_dir)
        finally:
            qwen.stop()
    summarize(args.out_dir)


if __name__ == "__main__":
    main()
