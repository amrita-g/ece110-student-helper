"""Fine-tune the answer writer (Qwen3.5-4B, 4-bit, LoRA = QLoRA) and search for the best settings.

Two stages, because validation loss is cheap but isn't what we care about:

  Stage A, loss search (no evaluation runs). A small coordinate search, each round building on the best so far:
     round 1  learning rate     2e-5, 5e-5, 1e-4                    (rank 8, 8 layers, Adam)
     round 2  adapter size      rank 16; 4 layers instead of 8      (at the best learning rate)
     round 3  optimizer         AdamW with weight decay 0.01        (at the best setting so far)
  Every run uses: LoRA dropout 0.05, cosine learning-rate decay after a short linear warm-up, gradient
  accumulation (effective batch 4), gradient checkpointing (memory), loss on the reply only (mask_prompt),
  and early stopping: validation loss every EVAL_EVERY steps; training stops when it hasn't improved for
  PATIENCE evaluations, and the checkpoint with the lowest validation loss is kept.

  Stage B, task search. The TOP runs by validation loss answer the dev questions with the full assistant
  (evaluate_assistant.py, config assistant_lora); the base model is scored on the same questions once.
  The run with the highest pass rate wins (validation loss breaks ties) and is copied to models/writer-lora.
  The dev set is the 42-question tutor test set; keep the 50-question set and any new held-out set for the
  final, one-time comparison.

Run from the project folder with the training environment (mlx-lm, matplotlib):
    .venv-sft/bin/python src/training/run_sft.py --quick          # 2-minute smoke test of the whole pipeline
    .venv-sft/bin/python src/training/run_sft.py                  # stage A then stage B (several hours)
    .venv-sft/bin/python src/training/run_sft.py --stage loss     # stage A only
    .venv-sft/bin/python src/training/run_sft.py --stage task     # stage B only, on the finished runs
Runs already finished are reused (delete results/6_lora_writer/<run>/ or pass --rerun to redo them).
Outputs:
    results/6_lora_writer/<run>/   config.json, log.txt, losses.csv, curve.png, dev_eval/ (stage B)
    results/6_lora_writer/summary.csv          every run: settings, validation loss, dev pass rate
    results/6_lora_writer/curves.png           all validation curves in one plot
    results/6_lora_writer/stage_b.png          dev pass rate of the top runs next to the base model
    models/lora_runs/<run>/                  each run's best adapter (not in git)
    models/writer-lora/                      the winner, used with --adapter models/writer-lora
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
DATA = Path("data/train/writer")
RUNS_DIR = Path("models/lora_runs")
FINAL_ADAPTER = Path("models/writer-lora")
RESULTS = Path("results/6_lora_writer")
DEV_SET = Path("data/validation/tutor_test_questions.jsonl")
SEARCH_PYTHON = Path(".venv/bin/python")   # the evaluation needs the search packages
FORMAT_FILE = "writer_format.json"         # written by build_sft_data.py; copied into every adapter folder

EPOCHS = 3                # upper limit; early stopping usually ends sooner
BATCH = 1
GRAD_ACCUMULATION = 4     # effective batch size 4
EVAL_EVERY = 50           # iterations (one training example each) between validation-loss checks
PATIENCE = 4              # checks without improvement before stopping (200 iterations)
MIN_IMPROVEMENT = 0.005
WARMUP = 10               # optimizer updates (each one = GRAD_ACCUMULATION examples)
TOP = 3                   # runs that go on to the task evaluation

LOSS_NUMBER = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TRAIN_LINE = re.compile(rf"^[ \t]*(?:Iter[ \t]+)?(\d+)(?::[ \t]*Train loss[ \t]+|[ \t]+)({LOSS_NUMBER})(?=[ \t,]|$)",
                        re.MULTILINE)
VAL_LINE = re.compile(rf"^[ \t]*(?:Iter[ \t]+)?(\d+)(?::[ \t]*Val loss[ \t]+|[ \t]+val[ \t]+)({LOSS_NUMBER})(?=[ \t,]|$)",
                      re.MULTILINE)


# ---------- the settings searched ----------

def setting(lr, rank=8, layers=8, optimizer="adam"):
    return {"learning_rate": lr, "rank": rank, "layers": layers, "optimizer": optimizer}


def run_name(s):
    return f"lr{s['learning_rate']:g}_r{s['rank']}_l{s['layers']}_{s['optimizer']}"


def rounds(best):
    """The settings of each round, given the best setting found so far (None before round 1)."""
    yield [setting(2e-5), setting(5e-5), setting(1e-4)]
    lr = best()["learning_rate"]
    yield [setting(lr, rank=16), setting(lr, layers=4)]
    yield [{**best(), "optimizer": "adamw"}]


def mlx_config(s, adapter_dir, iters):
    updates = max(iters // GRAD_ACCUMULATION, WARMUP + 1)   # the schedule counts optimizer updates, not examples
    return {
        "model": MODEL,
        "train": True,
        "data": str(DATA),
        "fine_tune_type": "lora",
        "mask_prompt": True,                     # learn the reply only, not the passages
        "batch_size": BATCH,
        "grad_accumulation_steps": GRAD_ACCUMULATION,
        "grad_checkpoint": True,
        "num_layers": s["layers"],
        "iters": iters,
        "learning_rate": s["learning_rate"],
        "lr_schedule": {"name": "cosine_decay", "warmup": WARMUP, "warmup_init": 1e-7,
                        "arguments": [s["learning_rate"], updates - WARMUP, s["learning_rate"] / 10]},
        "optimizer": s["optimizer"],
        "optimizer_config": {"adam": {}, "adamw": {"weight_decay": 0.01}},
        "lora_parameters": {"rank": s["rank"], "scale": 20.0, "dropout": 0.05},
        "steps_per_report": 5,
        "steps_per_eval": EVAL_EVERY,
        "save_every": EVAL_EVERY,                # a checkpoint at every evaluation, so the best can be kept
        "val_batches": -1,                       # the whole validation set every time
        "max_seq_length": 3072,                  # examples are capped at ~2,600 tokens by build_sft_data.py
        "seed": 0,
        "adapter_path": str(adapter_dir),
    }


# ---------- training one run ----------

def losses(log):
    log = ANSI_ESCAPE.sub("", log).replace("\r", "\n")
    return ([(int(i), float(v)) for i, v in TRAIN_LINE.findall(log)],
            [(int(i), float(v)) for i, v in VAL_LINE.findall(log)])


def train(s, iters):
    """Train one setting with early stopping. Returns its summary row."""
    name = run_name(s)
    out_dir, adapter_dir = RESULTS / name, RUNS_DIR / name
    shutil.rmtree(adapter_dir, ignore_errors=True)
    adapter_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_file = out_dir / "config.json"
    config_file.write_text(json.dumps(mlx_config(s, adapter_dir, iters), indent=2))   # JSON is valid YAML

    print(f"\n=== {name} ({iters} iterations at most) ===", flush=True)
    started, lines, stopped_early = time.time(), [], False
    best, since_best = float("inf"), 0
    with subprocess.Popen([sys.executable, "-m", "mlx_lm", "lora", "--config", str(config_file)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
            for _, value in VAL_LINE.findall(ANSI_ESCAPE.sub("", line)):
                value = float(value)
                if value < best - MIN_IMPROVEMENT:
                    best, since_best = value, 0
                else:
                    since_best += 1
                if since_best >= PATIENCE:
                    print(f"\nEarly stopping: no improvement in {PATIENCE} evaluations.", flush=True)
                    stopped_early = True
                    process.terminate()
    log = "".join(lines)
    (out_dir / "log.txt").write_text(log)
    if (DATA / FORMAT_FILE).exists():
        shutil.copy(DATA / FORMAT_FILE, adapter_dir / FORMAT_FILE)
    if process.returncode != 0 and not stopped_early:
        raise SystemExit(f"Training {name} failed (see {out_dir / 'log.txt'}).")

    train_loss, val_loss = losses(log)
    if not val_loss:
        raise SystemExit(f"No validation loss found in {out_dir / 'log.txt'}.")
    save_curve(name, train_loss, val_loss)
    best_val, best_iter = keep_best_checkpoint(adapter_dir, val_loss)
    return {"run": name, **s, "start_val_loss": val_loss[0][1], "best_val_loss": round(best_val, 4),
            "best_iteration": best_iter, "last_iteration": val_loss[-1][0], "stopped_early": int(stopped_early),
            "minutes": round((time.time() - started) / 60, 1), "dev_pass_rate": "", "dev_answer_correct": ""}


def keep_best_checkpoint(adapter_dir, val_loss):
    """adapters.safetensors becomes the checkpoint with the lowest validation loss; the others are deleted."""
    saved = {int(p.name.split("_")[0]): p for p in adapter_dir.glob("*_adapters.safetensors")}
    scored = [(loss, it) for it, loss in val_loss if it in saved]
    if not scored:
        print("No checkpoint matches a validation step; keeping the last adapter.")
        return min((loss, it) for it, loss in val_loss)
    best_val, best_iter = min(scored)
    shutil.copy(saved[best_iter], adapter_dir / "adapters.safetensors")
    for path in saved.values():
        path.unlink()
    return best_val, best_iter


def save_curve(name, train_loss, val_loss):
    out_dir = RESULTS / name
    with (out_dir / "losses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "split", "loss"])
        writer.writerows([(i, "train", v) for i, v in train_loss] + [(i, "valid", v) for i, v in val_loss])
    plt = pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    if train_loss:
        ax.plot(*zip(*train_loss), label="train", color="#4C78A8", linewidth=1.2, alpha=0.8)
    ax.plot(*zip(*val_loss), label="validation", color="#F58518", linewidth=2, marker="o", markersize=3)
    best_iter, best_val = min(val_loss, key=lambda point: point[1])
    ax.axvline(best_iter, color="gray", linestyle="--", linewidth=1)
    ax.annotate(f"best {best_val:.3f} @ {best_iter}", (best_iter, best_val), textcoords="offset points",
                xytext=(6, 10), fontsize=9, color="gray")
    ax.set(xlabel="Iteration", ylabel="Loss", title=f"Writer LoRA: {name}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "curve.png", dpi=150)
    plt.close(fig)


def pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib is not installed here, so no plots (the CSV files are saved).")
        return None


# ---------- stage B: the task evaluation ----------

def evaluate(config, out_dir, adapter=None, limit=None):
    """Run evaluate_assistant.py on the dev set and return its summary row for this config."""
    summary = out_dir / "summary.csv"
    if not summary.exists():
        command = [str(SEARCH_PYTHON), "-B", "-m", "src.evaluation.evaluate_assistant", config, "--model", MODEL,
                   "--test-file", str(DEV_SET), "--out-dir", str(out_dir)]
        command += ["--adapter", str(adapter)] if adapter else []
        command += ["--limit", str(limit)] if limit else []
        print("\n$ " + " ".join(command), flush=True)
        subprocess.run(command, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        if limit:   # quick tests are saved one folder down
            summary = out_dir / "quick_test" / "summary.csv"
    with summary.open() as file:
        return next(row for row in csv.DictReader(file) if row["config"] == config)


# ---------- the summary ----------

FIELDS = ["run", "learning_rate", "rank", "layers", "optimizer", "start_val_loss", "best_val_loss", "best_iteration",
          "last_iteration", "stopped_early", "minutes", "dev_pass_rate", "dev_answer_correct"]


def load_summary():
    path = RESULTS / "summary.csv"
    if not path.exists():
        return {}
    with path.open() as file:
        rows = {}
        for row in csv.DictReader(file):
            row.update(learning_rate=float(row["learning_rate"]), rank=int(row["rank"]), layers=int(row["layers"]),
                       best_val_loss=float(row["best_val_loss"]))
            rows[row["run"]] = row
        return rows


def save_summary(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: float(r["best_val_loss"]))
    with (RESULTS / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    plt = pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for row in ordered:
        path = RESULTS / row["run"] / "losses.csv"
        if path.exists():
            with path.open() as file:
                points = [(int(r["iteration"]), float(r["loss"])) for r in csv.DictReader(file) if r["split"] == "valid"]
            ax.plot(*zip(*points), marker="o", markersize=2.5, linewidth=1.5, label=row["run"])
    ax.set(xlabel="Iteration", ylabel="Validation loss", title="Writer LoRA: validation loss by setting")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "curves.png", dpi=150)
    plt.close(fig)


def stage_b_chart(base, top):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
    from plots import BEHAVIORS, grouped_bars
    keys = ["pass_rate", "answer_correct", "says_ask_ta"]
    def values(row):
        return [float(row[k]) if str(row.get(k, "")).strip() not in ("", "None") else None for k in keys]
    series = {"base model (no adapter)": values(base)}
    for row, result in top:
        series[f"{row['run']} (val {float(row['best_val_loss']):.3f})"] = values(result)
    grouped_bars(RESULTS / "stage_b.png", "Stage B: dev-set results, fine-tuned writers vs the base model",
                 [BEHAVIORS[k] for k in keys], series)


def check_data_format():
    """Refuse to train on data built with an older writer format (prompt, layout, memory or search changed)."""
    if not SEARCH_PYTHON.exists():   # e.g. on a machine with only the training environment
        print(f"Skipping the data-format check ({SEARCH_PYTHON} not found).")
        return
    check = ("import sys; sys.path.insert(0, 'src/rag'); from assistant import format_problem; "
             f"problem = format_problem({str(DATA)!r}); print(problem); sys.exit(1 if problem else 0)")
    result = subprocess.run([str(SEARCH_PYTHON), "-B", "-c", check], capture_output=True, text=True,
                            env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if result.returncode != 0:
        problem = result.stdout.strip() or result.stderr.strip().splitlines()[-1]
        raise SystemExit(f"{problem}.\nRebuild the data first:\n"
                         "    HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data")


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(description="Fine-tune the writer with LoRA and pick the best settings.")
    parser.add_argument("--stage", choices=["all", "loss", "task"], default="all")
    parser.add_argument("--rerun", action="store_true", help="retrain runs that already finished")
    parser.add_argument("--top", type=int, default=TOP, help="runs that go on to the task evaluation")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: one tiny run and 3 dev questions, saved under results/lora_writer_quick")
    args = parser.parse_args()

    global RESULTS, RUNS_DIR, FINAL_ADAPTER, EVAL_EVERY, PATIENCE, WARMUP
    if args.quick:
        RESULTS, RUNS_DIR = Path("results/lora_writer_quick"), Path("models/lora_runs_quick")
        FINAL_ADAPTER, EVAL_EVERY, PATIENCE, WARMUP = Path("models/writer-lora-quick"), 5, 99, 1
    for split in ("train", "valid"):
        if not (DATA / f"{split}.jsonl").is_file():
            raise SystemExit(f"{DATA}/{split}.jsonl is missing. First run:\n"
                             "    HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data")
    check_data_format()   # stage B too: it picks adapters by the data's writer format
    if args.stage in ("all", "loss"):
        # mlx_lm.lora builds its own prompt from the chat template (thinking on), which is not the prompt the
        # assistant gives the writer (chat_format.writer_prompt). Adapters trained that way start "thinking out
        # loud" when they answer, so stage A runs only on the cluster, which trains on the stored token ids.
        raise SystemExit("Stage A on the Mac (mlx_lm.lora) trains on a different prompt than the assistant uses. "
                         "Train on the cluster (src/training/train_lora_cluster.py), import the runs with "
                         "import_cluster_runs.py, then run: run_sft.py --stage task")
    n_train = sum(1 for line in (DATA / "train.jsonl").open() if line.strip())
    iters = 10 if args.quick else EPOCHS * n_train // BATCH
    summary = {} if args.quick else load_summary()

    if args.stage in ("all", "loss"):
        def best():
            return min(summary.values(), key=lambda r: float(r["best_val_loss"]))
        plan = [[setting(1e-4)]] if args.quick else rounds(lambda: {k: best()[k] for k in
                                                                   ("learning_rate", "rank", "layers", "optimizer")})
        for number, settings in enumerate(plan, 1):
            print(f"\n##### Round {number} #####", flush=True)
            for s in settings:
                name = run_name(s)
                if name in summary and not args.rerun and (RUNS_DIR / name / "adapters.safetensors").exists():
                    print(f"{name}: already trained (best validation loss {summary[name]['best_val_loss']})")
                    continue
                summary[name] = train(s, iters)
                save_summary(summary)
        print("\nStage A (best validation loss first):")
        for row in sorted(summary.values(), key=lambda r: float(r["best_val_loss"])):
            print(f"  {row['run']:28} best val {float(row['best_val_loss']):.4f} at {row['best_iteration']}")

    if args.stage in ("all", "task"):
        if not summary:
            raise SystemExit("No finished runs yet: run --stage loss first.")
        limit = 3 if args.quick else None
        # Only adapters made with the current writer format (the one the data was built with): validation losses
        # from different formats aren't comparable, and an adapter from an old format can't answer properly.
        format_path = DATA / FORMAT_FILE
        current = json.loads(format_path.read_text())["fingerprint"] if format_path.exists() else None
        def made_now(row):
            path = RUNS_DIR / row["run"] / FORMAT_FILE
            return current is not None and path.exists() and json.loads(path.read_text())["fingerprint"] == current
        eligible = [row for row in summary.values() if made_now(row)]
        skipped = sorted(row["run"] for row in summary.values() if not made_now(row))
        if skipped:
            print(f"Not evaluated (made with an older writer format): {', '.join(skipped)}")
        if not eligible:
            raise SystemExit("No adapter matches the current writer format: rebuild the data and retrain.")
        base = evaluate("assistant", RESULTS / "base_dev_eval", limit=limit)
        print(f"\nBase model on the dev set: pass rate {base['pass_rate']}")
        top = sorted(eligible, key=lambda r: float(r["best_val_loss"]))[:args.top]
        dev_results = []
        for row in top:
            result = evaluate("assistant_lora", RESULTS / row["run"] / "dev_eval", RUNS_DIR / row["run"], limit)
            row["dev_pass_rate"], row["dev_answer_correct"] = result["pass_rate"], result["answer_correct"]
            dev_results.append((row, result))
            save_summary(summary)
        winner = max(top, key=lambda r: (float(r["dev_pass_rate"]), -float(r["best_val_loss"])))
        stage_b_chart(base, dev_results)
        print("\nStage B (dev pass rate):")
        print(f"  {'base model (no adapter)':28} {base['pass_rate']}")
        for row in top:
            print(f"  {row['run']:28} {row['dev_pass_rate']}   (val loss {float(row['best_val_loss']):.4f})")
        if float(winner["dev_pass_rate"]) <= float(base["pass_rate"]):
            # never install an adapter that does worse than no adapter
            print(f"\nNo adapter beat the base model on the dev set, so {FINAL_ADAPTER} was left unchanged. "
                  "Report that and keep the base model.")
        else:
            shutil.rmtree(FINAL_ADAPTER, ignore_errors=True)
            FINAL_ADAPTER.mkdir(parents=True)
            for file_name in ("adapters.safetensors", "adapter_config.json", FORMAT_FILE):
                if (RUNS_DIR / winner["run"] / file_name).exists():
                    shutil.copy(RUNS_DIR / winner["run"] / file_name, FINAL_ADAPTER / file_name)
            print(f"\nWinner: {winner['run']} -> {FINAL_ADAPTER}")
    print(f"Table: {RESULTS / 'summary.csv'}   Curves: {RESULTS}/curves.png and {RESULTS}/<run>/curve.png")


if __name__ == "__main__":
    main()
