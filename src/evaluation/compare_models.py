"""Compare several local language models as the assistant's answer writer, on the same test questions.

Everything except the writer stays fixed: the same search, the same trained answer/abstain classifier,
the same guardrails and prompt, the same 42 test questions and the same grader as evaluate_assistant.py.
So differences between rows come from the model alone.

Models run one after another (three models would not fit in a laptop's memory at once); each model is
unloaded before the next one loads. A model that fails to download or load is reported and skipped.

Default models: the two strongest small models that run (and can be LoRA fine-tuned) with MLX on a
16 GB Mac, besides Qwen3-4B (4-bit MLX builds, ~2-3 GB each):
  qwen3.5-4b    mlx-community/Qwen3.5-4B-MLX-4bit         Alibaba, newest generation (March 2026)
  gemma4-e4b    mlx-community/gemma-4-E4B-it-qat-4bit     Google
Earlier single-model runs are reused instead of rerun, and added to the table when they exist:
  Qwen3-1.7B (results/1_model_selection/qwen3-1.7b/) and Qwen3-4B (results/1_model_selection/qwen3-4b/).

Run from the project folder (.venv). The first run downloads each model once (about 2-3 GB each), so
leave HF_HUB_OFFLINE unset the first time:
    python -B -m src.evaluation.compare_models                         # 2 models x (assistant, strict prompt)
    python -B -m src.evaluation.compare_models --limit 5               # quick test (quick_test/)
    python -B -m src.evaluation.compare_models --models qwen3-4b=Qwen/Qwen3-4B-MLX-4bit other=org/model
    python -B -m src.evaluation.compare_models --configs assistant      # only the full assistant
    python -B -m src.evaluation.compare_models --summary               # rebuild the table from saved results
Outputs, in results/1_model_selection/comparison/:
    <model>/<config>.csv      one row per question (same columns as evaluate_assistant)
    <model>/summary.csv       that model's summary
    summary.csv               all models in one table
    comparison.png            pass rate and correct answers per model (if matplotlib is installed)
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from src.evaluation.evaluate_assistant import CONFIGS, OUT_DIR as SINGLE_MODEL_DIR, TEST_FILE, run, summarize  # noqa: E402
from llm import Qwen as LocalModel  # noqa: E402   (the MLX worker runs any mlx-lm model, not only Qwen)
from search import Searcher  # noqa: E402

OUT_DIR = Path("results/1_model_selection/comparison")
DEFAULT_MODELS = {
    "qwen3.5-4b": "mlx-community/Qwen3.5-4B-MLX-4bit",
    "gemma4-e4b": "mlx-community/gemma-4-E4B-it-qat-4bit",
}
EARLIER_RUNS = {   # results from evaluate_assistant.py, reused as they are (including your human_pass grades)
    "qwen3-1.7b (earlier run)": SINGLE_MODEL_DIR,
    "qwen3-4b (earlier run)": SINGLE_MODEL_DIR.with_name(f"{SINGLE_MODEL_DIR.name}_qwen3-4b-mlx-4bit"),
}
DEFAULT_CONFIGS = ["assistant", "assistant_strict_prompt"]
SHOWN = ["model", "config", "pass_rate", "answer_correct", "says_ask_ta", "useful_hint_rate",
         "declines_off_topic", "answers_cited", "fallback_rate", "mean_seconds"]


def parse_models(items):
    if not items:
        return dict(DEFAULT_MODELS)
    models = {}
    for item in items:
        name, sep, repo = item.partition("=")
        if not sep:   # just a repo id: name it after the repo
            name, repo = item.split("/")[-1].lower(), item
        models[name] = repo
    return models


def evaluate_model(name, repo, configs, rows, out_dir, searcher, rerun):
    """Run every configuration for one model. Returns an error message, or None if it worked."""
    pending = [c for c in configs if rerun or not (out_dir / f"{c}.csv").exists()]
    if not pending:
        print(f"\n##### {name}: already done (use --rerun to redo)")
        return None
    print(f"\n##### {name} ({repo}) #####", flush=True)
    model = LocalModel(model=repo)
    started = time.perf_counter()
    try:
        model.start()   # load (and download) once up front, so a broken model is skipped, not retried 42 times
        for config in pending:
            run(config, rows, out_dir, model, searcher)
    except Exception as error:   # download or load failure, out of memory, ...
        traceback.print_exc()
        return f"{type(error).__name__}: {error}"
    finally:
        model.stop()   # free the memory before the next model loads
    (out_dir / "run_info.json").write_text(json.dumps(
        {"model": repo, "configs": pending, "minutes": round((time.perf_counter() - started) / 60, 1)}, indent=2))
    return None


def combined_table(models, base_dir, configs):
    table = []
    earlier = list(EARLIER_RUNS.items()) if base_dir == OUT_DIR else []   # not mixed into quick tests
    sources = earlier + [(name, base_dir / name) for name in models]
    for name, folder in sources:
        path = folder / "summary.csv" if folder else None
        if path is None or not path.exists():
            continue
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row["config"] in configs:
                table.append({"model": name, **row})
    return table


def plot(table, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: no comparison plot)")
        return
    rows = [r for r in table if r["config"] == "assistant"] or table
    labels = [r["model"] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(rows)), 4))
    width = 0.38
    ax.bar([i - width / 2 for i in x], [float(r["pass_rate"]) for r in rows], width, label="pass rate (all 42)")
    ax.bar([i + width / 2 for i in x], [float(r["answer_correct"]) for r in rows], width, label="correct answers (24 answerable)")
    ax.set_xticks(list(x), labels, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_title(f"Answer writer comparison ({rows[0]['config']} configuration)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="*", help="name=repo pairs or repo ids (default: the three above)")
    parser.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS, help=f"any of {CONFIGS}")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick test)")
    parser.add_argument("--rerun", action="store_true", help="redo models/configurations that already have results")
    parser.add_argument("--summary", action="store_true", help="only rebuild the combined table")
    args = parser.parse_args()

    models = parse_models(args.models)
    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown configuration(s) {unknown}. Choose from: {CONFIGS}")
    base_dir = OUT_DIR / "quick_test" if args.limit else OUT_DIR
    failures = {}
    if not args.summary:
        rows = [json.loads(line) for line in TEST_FILE.open(encoding="utf-8") if line.strip()]
        rows = rows[:args.limit] if args.limit else rows
        searcher = Searcher("sections")   # shared by every model
        for name, repo in models.items():
            out_dir = base_dir / name
            out_dir.mkdir(parents=True, exist_ok=True)
            error = evaluate_model(name, repo, args.configs, rows, out_dir, searcher, args.rerun or bool(args.limit))
            if error:
                failures[name] = error
                print(f"!! {name} skipped: {error}")
    for name in models:
        if (base_dir / name).exists() and any((base_dir / name / f"{c}.csv").exists() for c in args.configs):
            print(f"\n--- {name} ---")
            summarize(base_dir / name)

    table = combined_table(models, base_dir, args.configs)
    if not table:
        print("No results yet.")
        return
    base_dir.mkdir(parents=True, exist_ok=True)
    with (base_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("\n================ MODEL COMPARISON ================")
    print("  ".join(f"{c[:24]:>24}" if c == "model" else f"{c[:14]:>14}" for c in SHOWN))
    for row in sorted(table, key=lambda r: (r["config"], -float(r["pass_rate"]))):
        print("  ".join(f"{row[c]:>24}" if c == "model" else f"{str(row.get(c, '')):>14}" for c in SHOWN))
    print(f"\nSaved {base_dir / 'summary.csv'}")
    plot(table, base_dir / "comparison.png")
    for name, error in failures.items():
        print(f"Skipped {name}: {error}")


if __name__ == "__main__":
    main()
