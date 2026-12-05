"""Two LoRA sweeps on the 100-question sweep set (data/validation/lora_sweep_questions.jsonl).

Base model and LoRA differ ONLY in the adapter: the same ANSWER_PROMPT, chat template, search, gate,
guardrails, base-model hints and checks, temperature, seed and 512-token reply limit (mlx_worker.py).
Only adapters trained on data built with the current writer format are used (writer_format.json must match
assistant.writer_format()); adapters from before that change are refused.

1. RANK sweep. The rank is how closely LoRA approximates a full update of each weight matrix. Ranks 4, 8, 16, 32
   and 64 (all 32 layers, learning rate 5e-5, Adam, scale 20) are trained on the cluster, then imported:
     on the Mac:      HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data
     on the cluster:  sbatch src/training/cluster/train_writer.sbatch --layers 32 --rank 4 8 16 32 64 \\
                          --results results/lora_writer_cluster3 --runs models/lora_runs_cluster3
     on the Mac:      .venv-sft/bin/python src/training/import_cluster_runs.py \\
                          --results results/lora_writer_cluster3 --runs models/lora_runs_cluster3 --prefix gpu3_
   Every imported adapter is evaluated, also one that failed the import's answer check: the sweep shows the trend.

2. SCALE sweep (no training). A LoRA adapter changes each adapted weight to W + scale * B A; the adapters are
   trained with scale 20. The rank-8 adapter is evaluated at scale 0, 2.5, 5, 10, 15 and 20 (a copy whose
   config has another scale; the weights are linked, not copied), so the adapter's effect grows from none to
   full strength. Scale 20 is the rank-8 point of the rank sweep, so rank 8 isn't evaluated twice.
   Scale 0 adds exactly zero, so it must reproduce the base model reply for reply: scale0_check.txt says
   whether it does. If any reply differs, something besides the adapter differs between the two runs.

Run from the project folder (.venv; Qwen runs in .venv-sft by itself). Finished runs are skipped, so the
script can be stopped and started again (~17 minutes per run):
    .venv/bin/python -B src/training/lora_sweeps.py all        # base + ranks + scales, then the summary
    .venv/bin/python -B src/training/lora_sweeps.py rank       # base + the imported ranks
    .venv/bin/python -B src/training/lora_sweeps.py scale      # base + the scales of the rank-8 adapter
    .venv/bin/python -B src/training/lora_sweeps.py summary    # only the table, chart and scale-0 check
Outputs in results/7_lora_sweeps/:
    base/, rank/rank_<r>/, scale/scale_<s>/   evaluate_assistant.py results (one row per question)
    summary.csv                                 one row per run
    sweeps.png                                  pass rates vs rank and vs scale, base model for reference
    scale0_check.txt                            does scale 0 reproduce the base model?
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
sys.path.insert(0, str(ROOT / "src" / "rag"))
from plots import COLORS, GRID, MUTED, TEXT, pyplot  # noqa: E402

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
QUESTIONS = Path("data/validation/lora_sweep_questions.jsonl")
RUNS = Path("models/lora_runs")
RANK_PREFIX = "gpu3_lr5e-05_r"
RANK_SUFFIX = "_l32_adam"
SCALE_RANK = 8                                 # the adapter the scale sweep varies
SCALED = Path("models/lora_scale_sweep")       # its scaled copies
OUT = Path("results/7_lora_sweeps")
SCALES = [0, 2.5, 5, 10, 15, 20]
TRAINED_SCALE = 20.0
METRICS = {"pass_rate": "All questions", "answer_correct": "Answers correctly",
           "says_ask_ta": "Says manual doesn't cover it"}


# ---------- adapters ----------

def check_format(folder):
    """Refuse an adapter trained with a different prompt or input format than the assistant uses now."""
    from assistant import format_problem
    problem = format_problem(folder)
    if problem:
        raise SystemExit(f"Not used: {problem}. Rebuild the data (build_sft_data), retrain and import it.")


def rank_adapters():
    """{rank: adapter folder} for the imported rank-sweep runs."""
    found = {}
    for folder in sorted(RUNS.glob(f"{RANK_PREFIX}*{RANK_SUFFIX}")):
        rank = folder.name[len(RANK_PREFIX):-len(RANK_SUFFIX)]
        if rank.isdigit() and (folder / "adapters.safetensors").exists():
            found[int(rank)] = folder
    return found


def scaled_adapter(source, scale):
    """A copy of `source` whose config says `scale`; the weights file is a link to the original."""
    folder = SCALED / f"scale_{scale:g}"
    folder.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "adapter_config.json").read_text())
    if config["lora_parameters"]["scale"] != TRAINED_SCALE:
        raise SystemExit(f"{source} has scale {config['lora_parameters']['scale']}, expected {TRAINED_SCALE}")
    config["lora_parameters"]["scale"] = float(scale)
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2))
    shutil.copy(source / "writer_format.json", folder / "writer_format.json")
    weights = folder / "adapters.safetensors"
    if weights.is_symlink() or weights.exists():
        weights.unlink()
    weights.symlink_to(os.path.relpath((source / "adapters.safetensors").resolve(), folder.resolve()))
    return folder


# ---------- running evaluations ----------

def evaluate(config, out_dir, adapter=None):
    """One evaluate_assistant.py run on the sweep set; skipped if its results exist."""
    if (out_dir / f"{config}.csv").exists():
        print(f"{out_dir}/{config}: already done")
        return
    if adapter:
        check_format(adapter)
    command = [sys.executable, "-B", "-m", "src.evaluation.evaluate_assistant", config, "--model", MODEL,
               "--test-file", str(QUESTIONS), "--out-dir", str(out_dir)]
    if adapter:
        command += ["--adapter", str(adapter)]
    print(f"\n>>> {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1"}, check=True)


def rank_sweep():
    adapters = rank_adapters()
    if not adapters:
        print(f"No rank-sweep adapters ({RUNS}/{RANK_PREFIX}<rank>{RANK_SUFFIX}) yet: train and import them "
              "first (see the top of this file).")
        return
    for rank, folder in sorted(adapters.items()):
        if rank == SCALE_RANK:
            evaluate("assistant_lora", OUT / "scale" / f"scale_{TRAINED_SCALE:g}", scaled_adapter(folder, TRAINED_SCALE))
        else:
            evaluate("assistant_lora", OUT / "rank" / f"rank_{rank}", folder)


def scale_sweep():
    source = rank_adapters().get(SCALE_RANK)
    if source is None:
        print(f"No rank-{SCALE_RANK} adapter ({RUNS}/{RANK_PREFIX}{SCALE_RANK}{RANK_SUFFIX}) yet: the scale sweep "
              "needs it (see the top of this file).")
        return
    for scale in SCALES:
        evaluate("assistant_lora", OUT / "scale" / f"scale_{scale:g}", scaled_adapter(source, scale))


# ---------- summary ----------

def read_summary(folder, config):
    path = folder / "summary.csv"
    if not path.exists():
        return None
    for row in csv.DictReader(path.open(encoding="utf-8")):
        if row["config"] == config:
            return row
    return None


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def validation_losses():
    """Best validation loss of each run, from results/6_lora_writer/summary.csv (written by the import)."""
    path = Path("results/6_lora_writer/summary.csv")
    if not path.exists():
        return {}
    return {row["run"]: row.get("best_val_loss", "") for row in csv.DictReader(path.open(encoding="utf-8"))}


def collect():
    rows = []
    found = read_summary(OUT / "base", "assistant")
    if found:
        rows.append({"sweep": "base", "setting": "base model (no adapter)", "value": "", **found})
    losses = validation_losses()
    ranks = {rank: OUT / "rank" / f"rank_{rank}" for rank in rank_adapters()}
    ranks[SCALE_RANK] = OUT / "scale" / f"scale_{TRAINED_SCALE:g}"   # the same run as full-strength scale
    for rank in sorted(ranks):
        found = read_summary(ranks[rank], "assistant_lora")
        if found:
            rows.append({"sweep": "rank", "setting": f"rank {rank}", "value": rank,
                         "best_val_loss": losses.get(f"{RANK_PREFIX}{rank}{RANK_SUFFIX}", ""), **found})
    for scale in SCALES:
        found = read_summary(OUT / "scale" / f"scale_{scale:g}", "assistant_lora")
        if found:
            rows.append({"sweep": "scale", "setting": f"scale {scale:g}", "value": scale, **found})
    return rows


def rate(rows):
    values = [int(r["auto_pass"]) for r in rows.values() if str(r.get("auto_pass", "")).strip() != ""]
    return round(sum(values) / len(values), 3) if values else ""


def scale0_check():
    """Scale 0 must give exactly the base model's replies."""
    base_path = OUT / "base" / "assistant.csv"
    zero_path = OUT / "scale" / "scale_0" / "assistant_lora.csv"
    if not (base_path.exists() and zero_path.exists()):
        return None
    base = {r["id"]: r for r in csv.DictReader(base_path.open(encoding="utf-8"))}
    zero = {r["id"]: r for r in csv.DictReader(zero_path.open(encoding="utf-8"))}
    different = [qid for qid in base if qid in zero and base[qid]["reply"].strip() != zero[qid]["reply"].strip()]
    verdict = ("PASS: scale 0 reproduces the base model exactly, so the adapter is the only difference."
               if not different else
               f"FAIL: {len(different)} replies differ, so something besides the adapter differs between the runs.")
    lines = [f"Scale 0 vs base model: {len(base) - len(different)}/{len(base)} replies identical, "
             f"pass rate {rate(base)} vs {rate(zero)}.", verdict]
    for qid in different:
        lines += [f"\n{qid}  route {base[qid]['route']} vs {zero[qid]['route']}",
                  f"  base:    {base[qid]['reply'][:300]!r}", f"  scale 0: {zero[qid]['reply'][:300]!r}"]
    (OUT / "scale0_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return " ".join(lines[:2])


def draw(rows):
    plt = pyplot()
    if plt is None:
        return
    base = next((number(r["pass_rate"]) for r in rows if r["sweep"] == "base"), None)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, sweep, xlabel in [(axes[0], "rank", "LoRA rank (log scale; scale 20, all 32 layers)"),
                              (axes[1], "scale", f"LoRA scale of the rank-{SCALE_RANK} adapter (0 = no effect, 20 = as trained)")]:
        points = sorted((r for r in rows if r["sweep"] == sweep), key=lambda r: float(r["value"]))
        for color, (key, label) in zip(COLORS, METRICS.items()):
            xs = [float(r["value"]) for r in points if number(r.get(key)) is not None]
            ys = [number(r[key]) for r in points if number(r.get(key)) is not None]
            if xs:
                ax.plot(xs, ys, marker="o", markersize=6, linewidth=2, color=color, label=label)
        if base is not None:
            ax.axhline(base, color=MUTED, linestyle="--", linewidth=1.5, label="Base model, all questions")
        if sweep == "rank" and points:
            ax.set_xscale("log", base=2)
            ax.set_xticks([float(r["value"]) for r in points], [f"{float(r['value']):g}" for r in points])
        ax.set_xlabel(xlabel, color=TEXT)
        ax.set_title(f"{sweep.capitalize()} sweep" + ("" if points else " (not run yet)"), loc="left", color=TEXT)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Pass rate (100 questions)", color=TEXT)
    handles, labels = [], []
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    fig.savefig(OUT / "sweeps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary():
    rows = collect()
    if not rows:
        print("No sweep results yet.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["sweep", "setting", "value", "best_val_loss", "pass_rate", "answer_correct", "says_ask_ta",
              "useful_hint_rate", "asks_clarification", "declines_off_topic", "fallback_rate", "mean_seconds"]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    draw(rows)
    print(f"\n{'sweep':6} {'setting':26} {'pass':>6} {'correct':>8} {'abstain':>8} {'val loss':>9}")
    for r in rows:
        print(f"{r['sweep']:6} {r['setting']:26} {r['pass_rate']:>6} {r['answer_correct']:>8} {r['says_ask_ta']:>8} "
              f"{r.get('best_val_loss', ''):>9}")
    check = scale0_check()
    if check:
        print(f"\n{check}\n(details: {OUT / 'scale0_check.txt'})")
    print(f"\nSaved {OUT / 'summary.csv'} and {OUT / 'sweeps.png'}")


def main():
    parser = argparse.ArgumentParser(description="LoRA rank and scale sweeps on the 100-question sweep set.")
    parser.add_argument("step", choices=["all", "rank", "scale", "summary"])
    args = parser.parse_args()
    os.chdir(ROOT)
    if not QUESTIONS.exists():
        raise SystemExit(f"Missing {QUESTIONS}")
    if args.step != "summary":
        evaluate("assistant", OUT / "base")
    if args.step in ("rank", "all"):
        rank_sweep()
    if args.step in ("scale", "all"):
        scale_sweep()
    summary()


if __name__ == "__main__":
    main()
