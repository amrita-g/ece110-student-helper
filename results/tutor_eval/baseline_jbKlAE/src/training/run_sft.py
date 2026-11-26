"""Fine-tune Qwen3-1.7B with LoRA on the tutor data, with a small hyperparameter sweep.

For each setting in RUNS this script:
  1. trains a LoRA adapter with mlx_lm on data/sft/socratic_v2 (train + valid),
  2. saves the full log, a loss table, and a training-curve plot,
  3. keeps the checkpoint with the LOWEST VALIDATION LOSS (early stopping),
then copies the best run to models/socratic-lora-v2 (the adapter the tutor uses)
and writes a summary table for the README.

Run from the project folder with the training environment (needs mlx-lm, matplotlib):
    source .venv-sft/bin/activate
    python src/training/run_sft.py                 # all runs in RUNS
    python src/training/run_sft.py r8_lr5e-5       # just one run, by name
Outputs:
    results/training/<run>/log.txt, losses.csv, curve.png
    results/training/sweep_summary.csv
    models/sweep/<run>/                 every run's adapter (keep out of git)
    models/socratic-lora-v2/            the best run's adapter (used by the tutor)
"""
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

DATA = "data/sft/socratic_v2"
MODEL = "Qwen/Qwen3-1.7B-MLX-4bit"
SWEEP_DIR = Path("models/sweep")
FINAL_ADAPTER = Path("models/socratic-lora-v2")
RESULTS = Path("results/training")

# Settings shared by every run
BASE = {
    "model": MODEL,
    "train": True,
    "data": DATA,
    "fine_tune_type": "lora",
    "mask_prompt": True,        # learn only the tutor's reply, not the prompt
    "batch_size": 1,
    "num_layers": 16,           # LoRA on the last 16 transformer layers
    "iters": 500,               # about 2 passes over the 248 training examples
    "steps_per_report": 10,
    "steps_per_eval": 25,       # validation loss every 25 steps -> training curves
    "val_batches": -1,          # use the whole validation set each time
    "save_every": 25,           # a checkpoint at every evaluation, so we can keep the best one
    "max_seq_length": 2048,
    "seed": 0,
}

# The sweep. r8_lr1e-5 is the old adapter's setting (the starting point).
RUNS = {
    "r8_lr1e-5":  {"learning_rate": 1e-5, "lora_parameters": {"rank": 8,  "scale": 20.0, "dropout": 0.0}},
    "r8_lr5e-5":  {"learning_rate": 5e-5, "lora_parameters": {"rank": 8,  "scale": 20.0, "dropout": 0.0}},
    "r16_lr5e-5": {"learning_rate": 5e-5, "lora_parameters": {"rank": 16, "scale": 20.0, "dropout": 0.0}},
    "r8_lr1e-4":  {"learning_rate": 1e-4, "lora_parameters": {"rank": 8,  "scale": 20.0, "dropout": 0.0}},
}

LOSS_NUMBER = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

TRAIN_LINE = re.compile(
    rf"^[ \t]*(?:Iter[ \t]+)?(\d+)(?::[ \t]*Train loss[ \t]+|[ \t]+)"
    rf"({LOSS_NUMBER})(?=[ \t,]|$)",
    re.MULTILINE,
)
VAL_LINE = re.compile(
    rf"^[ \t]*(?:Iter[ \t]+)?(\d+)(?::[ \t]*Val loss[ \t]+|[ \t]+val[ \t]+)"
    rf"({LOSS_NUMBER})(?=[ \t,]|$)",
    re.MULTILINE,
)


def train(name, settings):
    """Run mlx_lm LoRA training, printing and saving its output. Returns the log text."""
    out_dir = RESULTS / name
    adapter_dir = SWEEP_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    adapter_dir.mkdir(parents=True)

    config = {**BASE, **settings, "adapter_path": str(adapter_dir)}
    config_file = out_dir / "config.yaml"
    config_file.write_text(json.dumps(config, indent=2))   # JSON is valid YAML

    print(f"\n=== {name}: rank {config['lora_parameters']['rank']}, lr {config['learning_rate']} ===", flush=True)
    lines = []
    with subprocess.Popen([sys.executable, "-m", "mlx_lm.lora", "--config", str(config_file)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    log = "".join(lines)
    (out_dir / "log.txt").write_text(log)
    if process.returncode != 0:
        raise SystemExit(f"Training {name} failed (see {out_dir / 'log.txt'}).")
    return log


def losses(log):
    log = ANSI_ESCAPE.sub("", log).replace("\r", "\n")
    train_loss = [(int(i), float(v)) for i, v in TRAIN_LINE.findall(log)]
    val_loss = [(int(i), float(v)) for i, v in VAL_LINE.findall(log)]
    return train_loss, val_loss


def save_curve(name, train_loss, val_loss):
    out_dir = RESULTS / name
    with (out_dir / "losses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "split", "loss"])
        writer.writerows([(i, "train", v) for i, v in train_loss] + [(i, "valid", v) for i, v in val_loss])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed in this environment, so no plot (losses.csv is saved).")
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*train_loss), label="train", color="#4C78A8", linewidth=1.5)
    ax.plot(*zip(*val_loss), label="validation", color="#F58518", linewidth=2, marker="o", markersize=3)
    best_iter, best_val = min(val_loss, key=lambda point: point[1])
    ax.axvline(best_iter, color="gray", linestyle="--", linewidth=1)
    ax.annotate(f"best val {best_val:.3f} @ {best_iter}", (best_iter, best_val),
                textcoords="offset points", xytext=(6, 10), fontsize=9, color="gray")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title(f"LoRA fine-tuning: {name}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "curve.png", dpi=150)
    plt.close(fig)


def keep_best_checkpoint(name, val_loss):
    """Make adapters.safetensors the checkpoint with the lowest validation loss (early stopping)."""
    adapter_dir = SWEEP_DIR / name
    saved = {int(path.name.split("_")[0]): path for path in adapter_dir.glob("*_adapters.safetensors")}
    scored = [(loss, it) for it, loss in val_loss if it in saved]
    if not scored:
        print("No checkpoint matches a validation step; keeping the final adapter.")
        return val_loss[-1][1], val_loss[-1][0]
    best_val, best_iter = min(scored)
    shutil.copy(adapter_dir / "adapters.safetensors", adapter_dir / "final_adapters.safetensors")
    shutil.copy(saved[best_iter], adapter_dir / "adapters.safetensors")
    for path in saved.values():   # the numbered checkpoints are no longer needed
        path.unlink()
    return best_val, best_iter


def main():
    names = sys.argv[1:] or list(RUNS)
    unknown = [n for n in names if n not in RUNS]
    if unknown:
        raise SystemExit(f"Unknown run(s) {unknown}. Choose from: {list(RUNS)}")
    for split in ("train", "valid"):
        if not Path(DATA, f"{split}.jsonl").is_file():
            raise SystemExit(f"{DATA}/{split}.jsonl is missing. Run: python -m src.training.build_sft_data")

    summary_file = RESULTS / "sweep_summary.csv"
    summary = {}
    if summary_file.exists():   # keep results of runs done earlier
        with summary_file.open() as file:
            summary = {row["run"]: row for row in csv.DictReader(file)}

    for name in names:
        started = time.time()
        train_loss, val_loss = losses(train(name, RUNS[name]))
        if not val_loss:
            raise SystemExit(f"No validation loss found in the {name} log.")
        save_curve(name, train_loss, val_loss)
        best_val, best_iter = keep_best_checkpoint(name, val_loss)
        summary[name] = {
            "run": name,
            "rank": RUNS[name]["lora_parameters"]["rank"],
            "learning_rate": RUNS[name]["learning_rate"],
            "start_val_loss": val_loss[0][1],
            "best_val_loss": round(best_val, 4),
            "best_iteration": best_iter,
            "final_val_loss": val_loss[-1][1],
            "final_train_loss": train_loss[-1][1] if train_loss else "",
            "minutes": round((time.time() - started) / 60, 1),
        }
        print(f"\n{name}: best validation loss {best_val:.4f} at iteration {best_iter}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = sorted(summary.values(), key=lambda row: float(row["best_val_loss"]))
    with summary_file.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best = rows[0]["run"]
    if FINAL_ADAPTER.exists():
        shutil.rmtree(FINAL_ADAPTER)
    FINAL_ADAPTER.mkdir(parents=True)
    for file_name in ("adapters.safetensors", "adapter_config.json"):
        shutil.copy(SWEEP_DIR / best / file_name, FINAL_ADAPTER / file_name)

    print("\nSweep summary (best first):")
    for row in rows:
        print(f"  {row['run']:12} best val {float(row['best_val_loss']):.4f} at iter {row['best_iteration']}")
    print(f"\nBest run: {best} -> copied to {FINAL_ADAPTER}")
    print(f"Table: {summary_file}   Curves: {RESULTS}/<run>/curve.png")


if __name__ == "__main__":
    main()