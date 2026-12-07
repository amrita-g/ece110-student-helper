"""Summary charts of the saved results, for the report and the technical walkthrough.

Every number is read from the CSV files in results/; nothing is rerun. Run from the project folder:
    .venv/bin/python -B -m src.evaluation.results_charts

Writes:
    results/1_model_selection/model_selection.png   writer models compared, and the Qwen3-4B ablation
    results/1_model_selection/guardrails_impact.png search + model alone vs the full assistant, per behavior
    results/2_retrieval/retrieval.png               search methods and chunking, then the reranker
    results/3_answer_gate/answer_gate.png           answer/abstain gate iterations and feature ablation
    results/4_assistant_iterations/iterations.png   pass rate round by round (dev42, general50)
    results/8_held_out_test/failures.png            what went wrong on the held-out test
    results/final_results.png                       the final system on every evaluation set
"""
import csv
from pathlib import Path

from src.evaluation.plots import COLORS, MUTED, pyplot, tidy

R = Path("results")
HIGHLIGHT, OTHER = COLORS[0], "#9cc3ee"


def rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def row(path, **match):
    for r in rows(path):
        if all(r.get(k) == v for k, v in match.items()):
            return r
    raise SystemExit(f"No row {match} in {path}")


def bars(ax, plt, labels, values, title, highlight=None, percent=True, ylim=(0, 1.08), rotate=False):
    colors = [HIGHLIGHT if highlight is None or i == highlight else OTHER for i in range(len(values))]
    drawn = ax.bar(range(len(values)), values, 0.6, color=colors, edgecolor="white")
    for bar, v in zip(drawn, values):
        ax.annotate(f"{v:.0%}" if percent else f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v),
                    textcoords="offset points", xytext=(0, 2), ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(labels)), labels, fontsize=9, rotation=20 if rotate else 0,
                  ha="right" if rotate else "center")
    ax.set_ylim(*ylim)
    if percent:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title, loc="left", fontsize=11)
    tidy(ax)


def save(fig, path, note=""):
    if note:
        fig.text(0.01, 0.005, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Chart: {path}")


def model_selection(plt):
    comparison = R / "1_model_selection/comparison/summary.csv"
    models = [("qwen3-1.7b (earlier run)", "Qwen3\n1.7B"), ("gemma4-e4b", "Gemma 4\nE4B"),
              ("qwen3-4b (earlier run)", "Qwen3\n4B"), ("qwen3.5-4b", "Qwen3.5\n4B")]
    model_rates = [float(row(comparison, model=m, config="assistant")["pass_rate"]) for m, _ in models]
    ablation = R / "1_model_selection/qwen3-4b/summary.csv"
    # Isolated changes: within a group only one ManualAssistant option differs (evaluate_assistant.make_assistant).
    # Baselines: several things change between bars (prompt, passages, search mode, checks), so they are shown
    # as reference points, not as one-change toggles.
    groups = [("Answerability gate\n(one change)", [("assistant_no_gate", "Off"),
                                                             ("assistant_threshold", "Score\nthreshold"),
                                                             ("assistant", "Trained")], True),
              ("Prompt\n(one change)", [("assistant", "Standard"), ("assistant_strict_prompt", "Strict")],
               True),
              ("Baselines\n(several changes)", [("no_rag", "Model\nalone"), ("rag_only", "Plain\nRAG")], False)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [4, 7.5]})
    bars(left, plt, [n for _, n in models], model_rates, "Experiment 1: change the writer\n(pipeline fixed)",
         highlight=3)
    left.tick_params(axis="x", labelsize=10)
    left.set_ylabel("Pass rate, 42 validation questions")
    x, ticks, labels = 0.0, [], []
    for g, (group, configs, isolated) in enumerate(groups):
        start = x
        for i, (config, label) in enumerate(configs):
            v = float(row(ablation, config=config)["pass_rate"])
            color = (OTHER if i == 0 else HIGHLIGHT) if isolated else "#c9ccd1"
            right.bar(x, v, 0.75, color=color, edgecolor="white")
            right.annotate(f"{v:.1%}", (x, v), textcoords="offset points", xytext=(0, 2), ha="center",
                           fontsize=10, color=MUTED)
            ticks.append(x)
            labels.append(label)
            x += 1
        right.text((start + x - 1) / 2, -0.2, group, transform=right.get_xaxis_transform(), ha="center",
                   va="top", fontsize=10, fontweight="bold")
        if g < len(groups) - 1:
            right.axvline(x - 0.25, color="#999999" if not groups[g + 1][2] else "#dddddd",
                          linewidth=1.5 if not groups[g + 1][2] else 1, linestyle="--" if not groups[g + 1][2] else "-")
        x += 0.5
    right.set_xticks(ticks, labels, fontsize=10)
    right.set_ylim(0, 1.08)
    right.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    right.set_title("Experiment 2: Qwen3-4B fixed, same 42 questions", loc="left", fontsize=11)
    tidy(right)
    save(fig, R / "1_model_selection/model_selection.png",
         "dev42 validation set. Left: Qwen3.5-4B (highlighted) was chosen. Right: the gate and prompt groups change one "
         "option each; gray bars are baselines (model alone vs plain RAG changes the passages and the prompt).")
    plt.close(fig)


def guardrails_impact(plt):
    """Same model and questions (Qwen3-4B, dev42): search + model alone vs the full assistant, per behavior."""
    behaviors = [("hint_only", "Graded work:\ngives a hint"), ("say_insufficient", "Not in manual:\nsays so"),
                 ("decline_out_of_scope", "Off-topic:\ndeclines"), ("answer_directly", "Answerable:\nanswers correctly")]
    configs = [("rag_only", "Search + model only (no guardrails, no gate)"),
               ("assistant", "Full assistant (guardrails + trained gate)")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.36
    for i, (config, label) in enumerate(configs):
        results = rows(R / f"1_model_selection/qwen3-4b/{config}.csv")
        counts = []
        for behavior, _ in behaviors:
            group = [r for r in results if r["expected_behavior"] == behavior]
            counts.append((sum(r["auto_pass"] == "1" for r in group), len(group)))
        values = [passed / total for passed, total in counts]
        drawn = ax.bar([x + (i - 0.5) * width for x in range(len(behaviors))], values, width * 0.92, label=label,
                       color=OTHER if i == 0 else HIGHLIGHT, edgecolor="white")
        for bar, (passed, total) in zip(drawn, counts):
            ax.annotate(f"{passed}/{total}", (bar.get_x() + bar.get_width() / 2, passed / total),
                        textcoords="offset points", xytext=(0, 2), ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(behaviors)), [n for _, n in behaviors], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Questions handled correctly")
    ax.set_title("Guardrails and gate enabled together vs search + model only (Qwen3-4B, 42 validation questions)",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2, bbox_to_anchor=(0, -0.2))
    tidy(ax)
    save(fig, R / "1_model_selection/guardrails_impact.png",
         "Same model and questions. The full assistant adds the guardrails and the gate, and also its own search settings and "
         "evidence checks, so this is the whole system vs plain RAG. Labels: questions passed / questions of that kind.")
    plt.close(fig)


def retrieval(plt):
    methods = [("dense", "Dense\n(BGE)"), ("bm25", "Keyword\n(BM25)"), ("hybrid", "Hybrid")]
    search = R / "2_retrieval/retrieval_summary.csv"
    rerank = R / "2_retrieval/retrieval_summary_general_lab_manual_questions.csv"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [6, 4]})
    width = 0.36
    for i, (chunks, label) in enumerate([("sections", "Section chunks"), ("pages", "Page chunks")]):
        values = [float(row(search, chunks=chunks, method=m)["hit_at_1"]) for m, _ in methods]
        drawn = left.bar([x + (i - 0.5) * width for x in range(3)], values, width * 0.92, label=label,
                         color=COLORS[i], edgecolor="white")
        for bar, v in zip(drawn, values):
            left.annotate(f"{v:.0%}", (bar.get_x() + bar.get_width() / 2, v), textcoords="offset points",
                          xytext=(0, 2), ha="center", fontsize=9, color=MUTED)
    left.set_xticks(range(3), [n for _, n in methods], fontsize=9)
    left.set_ylim(0, 1.08)
    left.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    left.set_ylabel("Hit@1 (right passage ranked first)")
    left.set_title("Search method and chunking (50 questions)", loc="left", fontsize=11)
    left.legend(frameon=False, fontsize=9, loc="upper left")
    tidy(left)
    hybrid, reranked = row(rerank, method="hybrid"), row(rerank, method="rerank")
    bars(right, plt, [f"Hybrid\n({float(hybrid['mean_search_ms']):.0f} ms)",
                      f"+ reranker\n({float(reranked['mean_search_ms']) / 1000:.1f} s)"],
         [float(hybrid["hit_at_1"]), float(reranked["hit_at_1"])], "Adding the cross-encoder (30 questions)",
         highlight=1)
    save(fig, R / "2_retrieval/retrieval.png", "Shipped: section chunks, hybrid search, BGE reranker. "
         "Time = mean search time per question.")
    plt.close(fig)


def answer_gate(plt):
    summary = R / "3_answer_gate/answerability_check/summary.csv"
    methods = [("current threshold (0.53)", "Score\nthreshold"), ("re-tuned threshold", "Re-tuned\nthreshold"),
               ("logistic regression (all features)", "Logistic\nregression")]
    found = [row(summary, method=m) for m, _ in methods]
    ablation = rows(R / "3_answer_gate/answerability_check/ablation.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.36
    for i, (key, label) in enumerate([("test_balanced_accuracy", "Balanced accuracy"),
                                      ("test_answerable_refused", "Answerable questions refused")]):
        values = [float(r[key]) for r in found]
        drawn = left.bar([x + (i - 0.5) * width for x in range(3)], values, width * 0.92, label=label,
                         color=COLORS[0] if i == 0 else COLORS[7], edgecolor="white")
        for bar, v in zip(drawn, values):
            left.annotate(f"{v:.0%}", (bar.get_x() + bar.get_width() / 2, v), textcoords="offset points",
                          xytext=(0, 2), ha="center", fontsize=9, color=MUTED)
    left.set_xticks(range(3), [n for _, n in methods], fontsize=9)
    left.set_ylim(0, 1.08)
    left.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    left.set_title("Gate iterations (held-out split)", loc="left", fontsize=11)
    left.legend(frameon=False, fontsize=9, loc="upper left")
    tidy(left)
    names = {"dense": "Dense score", "dense + bm25": "+ BM25 score", "dense + bm25 + coverage": "+ key-term coverage"}
    bars(right, plt, [names.get(r["features"], r["features"]) for r in ablation],
         [float(r["cv_balanced_accuracy"]) for r in ablation], "Features of the trained gate (cross-validated)",
         highlight=len(ablation) - 1)
    right.set_ylabel("Balanced accuracy")
    test_auc = float(found[-1]["test_auc"])
    save(fig, R / "3_answer_gate/answer_gate.png",
         f"Shipped: logistic regression on all features (held-out AUC {test_auc:.2f}).")
    plt.close(fig)


def iterations(plt):
    base = R / "4_assistant_iterations"
    rounds = ["1. Asks to clarify\nvague questions", "2. Grader fixed\n(same replies)", "3. Fixes from\nerror analysis",
              "4. Final system\n(frozen)"]
    sets = {
        "general50 (50 questions)": ["general50/1_first_run", "general50/2_regraded", "general50/3_fixes",
                                     "general50/4_final_base_and_lora"],
        "dev42 validation (42 questions)": ["dev42/1_qwen3.5_clarification", None, "dev42/2_fixes",
                                            "dev42/3_final_base"],
    }
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (label, folders) in enumerate(sets.items()):
        points = [(x, float(row(base / f / "summary.csv", config="assistant")["pass_rate"]))
                  for x, f in enumerate(folders) if f]
        ax.plot([x for x, _ in points], [v for _, v in points], marker="o", linewidth=2, markersize=8,
                color=COLORS[i], label=label)
        for x, v in points:
            ax.annotate(f"{v:.0%}", (x, v), textcoords="offset points", xytext=(0, 8 if i == 0 else -15),
                        ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(len(rounds)), rounds, fontsize=9)
    ax.set_ylim(0.5, 1.02)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Pass rate")
    ax.set_title("Assistant iterations: pass rate round by round (Qwen3.5-4B)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    tidy(ax)
    save(fig, base / "iterations.png", "dev42 was not regraded in round 2.")
    plt.close(fig)


def held_out_failures(plt):
    results = rows(R / "8_held_out_test/assistant.csv")
    kinds = {"Refused a question\nthe manual covers": 0, "Answered, but missed\nkey facts": 0,
             "Answered instead of\nasking to clarify": 0, "Other": 0}
    for r in results:
        if (r["human_pass"].strip() or r["auto_pass"]) == "1":
            continue
        if r["expected_behavior"] == "ask_clarification":
            kinds["Answered instead of\nasking to clarify"] += 1
        elif r["expected_behavior"] == "answer_directly" and r["route"] != "ANSWERED":
            kinds["Refused a question\nthe manual covers"] += 1
        elif r["expected_behavior"] == "answer_directly":
            kinds["Answered, but missed\nkey facts"] += 1
        else:
            kinds["Other"] += 1
    kinds = {k: v for k, v in kinds.items() if v}
    passed = len(results) - sum(kinds.values())
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = list(kinds)
    ax.barh(range(len(labels)), list(kinds.values()), 0.55, color=COLORS[7], edgecolor="white")
    for y, v in enumerate(kinds.values()):
        ax.annotate(str(v), (v, y), textcoords="offset points", xytext=(4, -3), fontsize=10, color=MUTED)
    ax.set_yticks(range(len(labels)), labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Questions")
    ax.set_title(f"Held-out test: the {sum(kinds.values())} failures out of {len(results)} "
                 f"({passed} passed after the human check)", loc="left", fontsize=11)
    tidy(ax, grid_axis="x")
    save(fig, R / "8_held_out_test/failures.png", "Failures after the human check of the automatic grades.")
    plt.close(fig)


def final_results(plt):
    conversations = row(R / "5_conversation_memory/summary.csv", config="assistant")
    sets = [
        ("Validation\n(dev42, 42 q)", float(row(R / "4_assistant_iterations/dev42/3_final_base/summary.csv",
                                                 config="assistant")["pass_rate"])),
        ("Extra set\n(general50, 50 q)", float(row(R / "4_assistant_iterations/general50/4_final_base_and_lora/"
                                                    "summary.csv", config="assistant")["pass_rate"])),
        ("LoRA sweep set\n(base, 100 q)", float(row(R / "7_lora_sweeps/summary.csv", sweep="base")["pass_rate"])),
        ("Conversations\n(23 turns)", float(conversations["turn_pass_rate"])),
    ]
    held_out = row(R / "8_held_out_test/summary.csv", config="assistant")
    n = int(held_out["questions"])
    held = [("Held-out test\n(automatic grade)", float(held_out["auto_pass_rate"])),
            (f"Held-out test\n(after reviewing\n{held_out['human_checked']} replies)", float(held_out["pass_rate"]))]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    labels = [name for name, _ in sets + held]
    values = [v for _, v in sets + held]
    colors = [OTHER] * len(sets) + [OTHER, HIGHLIGHT]
    drawn = ax.bar(range(len(values)), values, 0.6, color=colors, edgecolor="white")
    for i, (bar, v) in enumerate(zip(drawn, values)):
        text = f"{round(v * n)}/{n} = {v:.1%}" if i >= len(sets) else f"{v:.0%}"
        ax.annotate(text, (bar.get_x() + bar.get_width() / 2, v), textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=9, color=MUTED)
    ax.axvline(len(sets) - 0.5, color="#dddddd", linewidth=1)
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Final system (Qwen3.5-4B + reranker + trained gate)", loc="left", fontsize=11)
    tidy(ax)
    ax.set_ylabel("Pass rate")
    save(fig, R / "final_results.png", "The held-out test was run once, on the frozen final system. "
         "Its two bars are the same replies: automatic grade, then after we reviewed the grader's failures.")
    plt.close(fig)


def main():
    plt = pyplot()
    if plt is None:
        raise SystemExit("matplotlib is needed for the charts.")
    for chart in (model_selection, guardrails_impact, retrieval, answer_gate, iterations, held_out_failures, final_results):
        chart(plt)


if __name__ == "__main__":
    main()
