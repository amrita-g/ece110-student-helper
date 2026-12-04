"""Charts for the evaluation and training results (PNG files, for the report).

Used by evaluate_assistant.py, evaluate_conversations.py, build_sft_data.py and run_sft.py, and on its own to
compare saved evaluation runs side by side:

    python -B -m src.evaluation.plots results/4_assistant_iterations/dev42/3_final_base results/dev42_lora --out results/dev42_compare.png
    python -B -m src.evaluation.plots results/4_assistant_iterations/dev42/3_final_base --configs assistant assistant_no_rerank

Each folder needs the summary.csv that evaluate_assistant.py writes. Needs matplotlib
(.venv/bin/pip install matplotlib); without it the CSV files are still saved and no chart is drawn.
"""
import argparse
import csv
from pathlib import Path

# Categorical colors in fixed order (series 1, 2, 3, ...), never cycled.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
GOOD, BAD = "#008a17", "#ec4647"

# Pass rates by expected behavior, as named in evaluate_assistant's summary.csv.
BEHAVIORS = {
    "pass_rate": "All questions",
    "answer_correct": "Answers\ncorrectly",
    "useful_hint_rate": "Useful hint\n(graded work)",
    "says_ask_ta": "Says manual\ndoesn't cover it",
    "declines_off_topic": "Declines\noff-topic",
    "asks_clarification": "Asks to\nclarify",
}


def pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed in this environment, so no chart was drawn "
              "(install it with: pip install matplotlib). The CSV files are saved.")
        return None
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
    return plt


def tidy(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def grouped_bars(path, title, groups, series, ylabel="Pass rate", ylim=(0, 1.05), percent=True, note=""):
    """groups: x-axis labels; series: {name: [value per group]} (None = no bar). Saves a PNG."""
    plt = pyplot()
    if plt is None:
        return
    n = len(series)
    width = min(0.8 / max(n, 1), 0.3)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(groups) * max(n, 2) * 0.55 + 2), 4.4))
    for i, (name, values) in enumerate(series.items()):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        shown = [(x, v) for x, v in zip(xs, values) if v is not None]
        if not shown:
            continue
        bars = ax.bar([x for x, _ in shown], [v for _, v in shown], width * 0.92, label=name,
                      color=COLORS[i % len(COLORS)], edgecolor="white", linewidth=1)
        if n <= 4:   # selective direct labels: only when they stay readable
            for bar, (_, v) in zip(bars, shown):
                ax.annotate(f"{v:.0%}" if percent else f"{v:g}", (bar.get_x() + bar.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 2), ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(range(len(groups)), groups, fontsize=9)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if percent:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title, loc="left", fontsize=12)
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    tidy(ax)
    if n > 1:
        columns = min(n, 4) if max(len(name) for name in series) < 22 else 2
        ax.legend(frameon=False, fontsize=9, ncol=columns, loc="upper left", bbox_to_anchor=(0, -0.16))
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart: {path}")


def read_summary(folder):
    path = Path(folder) / "summary.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run evaluate_assistant.py (or --summary) for that folder first.")
    with path.open() as file:
        return list(csv.DictReader(file))


def summary_chart(rows, path, title):
    """One evaluation folder: pass rate by expected behavior, one bar per configuration."""
    behaviors = [b for b in BEHAVIORS if any(number(r.get(b)) is not None for r in rows)]
    series = {r["config"]: [number(r.get(b)) for b in behaviors] for r in rows}
    n_questions = rows[0].get("questions", "?") if rows else "?"
    grouped_bars(path, title, [BEHAVIORS[b] for b in behaviors], series,
                 note=f"{n_questions} questions; each group only counts the questions with that expected behavior.")


def main():
    parser = argparse.ArgumentParser(description="Compare saved evaluation runs in one chart.")
    parser.add_argument("folders", nargs="+", type=Path, help="evaluation folders that contain summary.csv")
    parser.add_argument("--configs", nargs="*", help="only these configurations (default: all in each folder)")
    parser.add_argument("--out", type=Path, help="PNG to write (default: <first folder>/compare.png)")
    args = parser.parse_args()

    rows = []
    for folder in args.folders:
        for row in read_summary(folder):
            if not args.configs or row["config"] in args.configs:
                label = row["config"] if len(args.folders) == 1 else f"{folder.name}: {row['config']}"
                rows.append({**row, "config": label})
    if not rows:
        raise SystemExit("No matching configurations.")
    out = args.out or args.folders[0] / "compare.png"
    summary_chart(rows, out, "Pass rate by expected behavior")


if __name__ == "__main__":
    main()
