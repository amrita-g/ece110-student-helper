"""Fine-tune the answer writer on a CUDA GPU (college cluster) with PyTorch + PEFT.

The training data stores the exact token ids the assistant gives the writer (prompt_ids, made on the Mac by
chat_format.writer_prompt) and the reply's ids (completion_ids). This script trains on those ids and never
applies a chat template itself, so training and answering can't disagree on the prompt: that disagreement made
the first adapters start every reply with "Thinking Process: ..." and score 0.29 against the base model's 0.79.

Before training it checks:
  - the data has token ids and matches the Mac's tokenizer (data/train/writer/tokenizer_check.json);
  - the prompt ends with the closed think block, so the reply starts right after it.
For every run it also WRITES ANSWERS: greedy replies to a few validation examples, from the untrained model and
from the best checkpoint, with the same 512-token limit as the assistant. They are scored on finishing (stops
by itself), no thinking out loud, NOT_IN_MANUAL when expected (and only then), and a [n] citation in answers.
A run whose answers fail these checks is flagged in the log and in summary.csv, whatever its validation loss.

Default search: learning rate 5e-5, rank 8, Adam (the best setting of the first search), on the last 16, 24 and
32 layers (Qwen3.5-4B has 32, so 32 = all of them). Other settings: --layers, --lr, --rank (one run per
layers x rank pair), and --results / --runs for the output folders.

Rank sweep (all 32 layers; rank 8 is the round-2 run, so it isn't retrained). lora_alpha = 20 x rank keeps the
adapter's scale at 20 for every rank, so only the rank (how closely LoRA approximates a full update) changes:
    python -u src/training/train_lora_cluster.py --layers 32 --rank 4 16 32 64 \
        --results results/lora_writer_cluster3 --runs models/lora_runs_cluster3

Files the cluster needs (same folder layout as the repository root):
    data/train/writer/train.jsonl, valid.jsonl, tokenizer_check.json
    src/training/train_lora_cluster.py, src/training/cluster/requirements.txt, src/training/cluster/train_writer.sbatch
Run (from that folder):
    python -u src/training/train_lora_cluster.py --quick     # ~5-minute check that everything works
    python -u src/training/train_lora_cluster.py             # the layer sweep
Outputs (bring both folders back to the Mac):
    results/lora_writer_cluster2/   summary.csv, curves.png, answers.png,
                                    <run>/ (config.json, log.txt, losses.csv, curve.png, answers.jsonl)
    models/lora_runs_cluster2/      <run>/ (adapter_model.safetensors, adapter_config.json): best checkpoint
Then on the Mac:
    .venv-sft/bin/python src/training/import_cluster_runs.py     # converts to MLX and writes test answers again
    .venv-sft/bin/python src/training/run_sft.py --stage task
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import time

import torch

HF_MODEL = "Qwen/Qwen3.5-4B"   # the full-precision model that mlx-community/Qwen3.5-4B-MLX-4bit was made from
DATA = Path("data/train/writer")
RESULTS = Path("results/lora_writer_cluster2")
RUNS_DIR = Path("models/lora_runs_cluster2")

EPOCHS = 3
GRAD_ACCUMULATION = 4
EVAL_EVERY = 25      # examples; the first search's best checkpoints fell between two checks 50 apart
PATIENCE = 4
MIN_IMPROVEMENT = 0.005
WARMUP = 10          # optimizer updates
SCALE = 20.0         # LoRA scale (MLX): PEFT's alpha = SCALE x rank
DROPOUT = 0.05
MAX_LENGTH = 8192    # tokens; no example is this long
SEED = 0
REPLY_TOKENS = 512   # the assistant's limit for the writer's reply (mlx_worker.py)
ANSWER_CHECKS = 12   # validation examples answered per run: 8 with an answer, 4 NOT_IN_MANUAL
NOT_IN_MANUAL = "NOT_IN_MANUAL"
THINK_CLOSE = "</think>\n\n"
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
CHECKS = ["finished", "no_thinking", "abstain_right", "cited"]
FIELDS = ["run", "learning_rate", "rank", "layers", "optimizer", "start_val_loss", "best_val_loss", "best_iteration",
          "last_iteration", "stopped_early", "minutes",
          *[f"base_{c}" for c in CHECKS], *CHECKS, "answers_ok", "dev_pass_rate", "dev_answer_correct"]


# ---------- settings ----------

def setting(lr, rank=8, layers=16, optimizer="adam"):
    return {"learning_rate": lr, "rank": rank, "layers": layers, "optimizer": optimizer}


def run_name(s):
    return f"lr{s['learning_rate']:g}_r{s['rank']}_l{s['layers']}_{s['optimizer']}"


# ---------- data ----------

def data_fingerprint(data_dir):
    digest = hashlib.sha256()
    for split in ("train", "valid"):
        digest.update((data_dir / f"{split}.jsonl").read_bytes())
    return digest.hexdigest()[:16]


def read_split(data_dir, split):
    with (data_dir / f"{split}.jsonl").open(encoding="utf-8") as file:
        examples = [json.loads(line) for line in file if line.strip()]
    if examples and "prompt_ids" not in examples[0]:
        raise SystemExit(f"{data_dir}/{split}.jsonl has no token ids: it was built before the prompt fix. "
                         "Rebuild it on the Mac (build_sft_data.py) and upload it again.")
    return examples


def check_tokenizer(tokenizer, data_dir, example):
    """The cluster's tokenizer must give the same ids as the Mac's, and the prompt must end with the closed
    think block, or the adapter learns a prompt the assistant never sends."""
    expected = json.loads((data_dir / "tokenizer_check.json").read_text())
    probe = "Use pin 12 [1].\n</think>\n\nNOT_IN_MANUAL<|im_end|>"
    got = list(tokenizer.encode(probe, add_special_tokens=False))
    if got != expected["probe_ids"]:
        raise SystemExit(f"The tokenizer here gives different ids than {expected['model']} on the Mac:\n"
                         f"  here {got}\n  Mac  {expected['probe_ids']}")
    tail = tokenizer.decode(example["prompt_ids"][-8:])
    if not tail.endswith(THINK_CLOSE):
        raise SystemExit(f"The training prompts don't end with a closed think block ({tail!r}): rebuild the data.")
    print(f"Tokenizer matches the Mac's; prompts end with {tail[-30:]!r}", flush=True)


def to_tensors(example):
    """Loss on the reply only: the prompt's labels are -100."""
    prompt, reply = example["prompt_ids"], example["completion_ids"]
    ids = (prompt + reply)[:MAX_LENGTH]
    labels = ([-100] * len(prompt) + reply)[:MAX_LENGTH]
    return torch.tensor([ids]), torch.tensor([labels])


def answer_examples(valid, n):
    """A fixed mix of validation examples to answer: two thirds expect an answer, one third NOT_IN_MANUAL."""
    answers = [e for e in valid if e["messages"][-1]["content"] != NOT_IN_MANUAL]
    abstains = [e for e in valid if e["messages"][-1]["content"] == NOT_IN_MANUAL]
    n_abstain = min(len(abstains), max(1, n // 3))
    return answers[:n - n_abstain] + abstains[:n_abstain]


# ---------- model ----------

def load_model(name):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    return model


def decoder_layers(model):
    found = {}
    for name, module in model.named_modules():
        match = LAYER.search(name)
        if isinstance(module, torch.nn.Linear) and match and not re.search(r"visual|vision|mtp", name):
            found.setdefault(int(match[1]), []).append((name, match[2]))
    return found


def lora_targets(model, n_layers):
    """Every linear layer inside the last n_layers decoder blocks (what MLX's num_layers does).
    Returns (module names, keys within a block)."""
    found = decoder_layers(model)
    last = sorted(found)[-n_layers:]
    names = [name for i in last for name, _ in found[i]]
    keys = sorted({key for i in last for _, key in found[i]})
    return names, keys


def with_lora(model, s):
    from peft import LoraConfig, get_peft_model
    names, keys = lora_targets(model, s["layers"])
    config = LoraConfig(r=s["rank"], lora_alpha=SCALE * s["rank"], lora_dropout=DROPOUT, target_modules=names,
                        bias="none")
    model = get_peft_model(model, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model, keys


def schedule(optimizer, lr, updates):
    """Linear warm-up from ~0, then cosine decay to lr/10 (MLX's cosine_decay with warmup)."""
    start, end = 1e-7 / lr, 0.1
    decay = max(updates - WARMUP, 1)

    def factor(step):
        if step < WARMUP:
            return start + (1 - start) * step / WARMUP
        progress = min(step - WARMUP, decay) / decay
        return end + (1 - end) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def validation_loss(model, valid):
    """Token-weighted mean loss over the whole validation set."""
    model.eval()
    total, tokens = 0.0, 0
    for ids, labels in valid:
        n = int((labels[0, 1:] != -100).sum())
        if n:
            loss = model(input_ids=ids.cuda(), labels=labels.cuda()).loss
            total, tokens = total + float(loss) * n, tokens + n
    model.train()
    return total / max(tokens, 1)


# ---------- answer check: what the assistant will actually get ----------

def words(text):
    return set(re.findall(r"[a-z0-9]+", re.sub(r"\[\d+\]", " ", text.lower())))


def score_answer(text, finished, reference):
    expect_abstain = reference.strip() == NOT_IN_MANUAL
    said_abstain = NOT_IN_MANUAL in text
    return {
        "finished": finished,
        "no_thinking": not ("<think>" in text or "</think>" in text or text.lstrip().lower().startswith("thinking")),
        "abstain_right": said_abstain == expect_abstain,
        # citations only make sense for answers
        "cited": None if expect_abstain else bool(re.search(r"\[\d+\]", text)),
        "word_recall": round(len(words(reference) & words(text)) / max(len(words(reference)), 1), 3),
    }


@torch.no_grad()
def write_answers(model, tokenizer, examples):
    """Greedy replies from the exact training prompt, at most REPLY_TOKENS tokens, like the assistant."""
    model.eval()
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    stop = [i for i in {end_id, tokenizer.eos_token_id} if i is not None]
    rows = []
    for example in examples:
        prompt = torch.tensor([example["prompt_ids"]]).cuda()
        out = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=REPLY_TOKENS,
                             do_sample=False, eos_token_id=stop, pad_token_id=stop[0], use_cache=True)
        new = out[0, prompt.shape[1]:].tolist()
        finished = bool(new) and new[-1] in stop
        text = tokenizer.decode(new, skip_special_tokens=True).strip()
        reference = example["messages"][-1]["content"]
        rows.append({"question": example["messages"][1]["content"][-200:], "reference": reference, "reply": text,
                     **score_answer(text, finished, reference)})
    model.train()
    return rows


def rates(rows):
    out = {}
    for check in CHECKS:
        values = [r[check] for r in rows if r[check] is not None]
        out[check] = round(sum(values) / len(values), 3) if values else ""
    return out


def answers_ok(r):
    """The trained writer must not be broken in the way the first adapters were."""
    return (r["finished"] != "" and r["finished"] >= 0.9 and r["no_thinking"] == 1.0
            and r["abstain_right"] != "" and r["abstain_right"] >= 0.75)


# ---------- one run ----------

def train(s, train_set, valid, checks, tokenizer, args):
    name = run_name(s)
    out_dir, adapter_dir = RESULTS / name, RUNS_DIR / name
    shutil.rmtree(adapter_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (out_dir / "log.txt").open("w")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    torch.manual_seed(SEED)
    model, keys = with_lora(load_model(args.model), s)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = (torch.optim.AdamW(params, lr=s["learning_rate"], weight_decay=0.01) if s["optimizer"] == "adamw"
                 else torch.optim.Adam(params, lr=s["learning_rate"]))
    iters = args.iters or EPOCHS * len(train_set)
    scheduler = schedule(optimizer, s["learning_rate"], max(iters // GRAD_ACCUMULATION, WARMUP + 1))
    config = {"model": args.model, "data": str(args.data), "data_fingerprint": data_fingerprint(args.data),
              **s, "lora_scale": SCALE, "lora_alpha": SCALE * s["rank"], "dropout": DROPOUT, "lora_keys": keys,
              "grad_accumulation": GRAD_ACCUMULATION, "max_iterations": iters, "eval_every": args.eval_every,
              "patience": args.patience, "warmup_updates": WARMUP, "trainable_parameters": trainable,
              "prompt": "stored token ids (chat_format.writer_prompt)", "gpu": torch.cuda.get_device_name(0)}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    say(f"\n=== {name}: {trainable / 1e6:.2f}M trainable parameters, {iters} iterations at most "
        f"on {config['gpu']} ===")

    started = time.time()
    # LoRA starts at zero (B = 0), so before training this is exactly the base model.
    base_rows = write_answers(model, tokenizer, checks)
    base_rates = rates(base_rows)
    say(f"Answers before training: {base_rates}")

    rng = random.Random(SEED)
    order = []
    train_loss, val_loss, recent = [], [], []
    first = validation_loss(model, valid)
    val_loss.append((0, first))
    best, best_iter, since_best, stopped_early = first, 0, 0, False
    say(f"iter     0  val {first:.3f}")
    model.train()
    for it in range(1, iters + 1):
        if not order:
            order = list(range(len(train_set)))
            rng.shuffle(order)
        ids, labels = train_set[order.pop()]
        loss = model(input_ids=ids.cuda(), labels=labels.cuda()).loss
        (loss / GRAD_ACCUMULATION).backward()
        recent.append(float(loss))
        if it % GRAD_ACCUMULATION == 0 or it == iters:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if it % 5 == 0:
            train_loss.append((it, sum(recent) / len(recent)))
            say(f"iter {it:5d}  train {train_loss[-1][1]:.3f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                f"memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            recent = []
        if it % args.eval_every == 0 or it == iters:
            value = validation_loss(model, valid)
            val_loss.append((it, value))
            if value < best - MIN_IMPROVEMENT:
                best, best_iter, since_best = value, it, 0
                model.save_pretrained(adapter_dir)   # keep the best checkpoint only
                say(f"iter {it:5d}  val {value:.3f}  (best so far: saved)")
            else:
                since_best += 1
                say(f"iter {it:5d}  val {value:.3f}  ({since_best} without improvement)")
            if since_best >= args.patience:
                say(f"Early stopping: no improvement in {args.patience} evaluations.")
                stopped_early = True
                break
    if not (adapter_dir / "adapter_config.json").exists():   # never improved on the untrained model
        model.save_pretrained(adapter_dir)
        say("Validation loss never improved; saved the last adapter.")

    # Answers from the checkpoint that was kept (the best one), not from the last step.
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(str(adapter_dir / "adapter_model.safetensors")))
    rows = write_answers(model, tokenizer, checks)
    tuned_rates = rates(rows)
    ok = answers_ok(tuned_rates)
    with (out_dir / "answers.jsonl").open("w", encoding="utf-8") as file:
        for before, after in zip(base_rows, rows):
            file.write(json.dumps({"question": after["question"], "reference": after["reference"],
                                   "base_reply": before["reply"], "reply": after["reply"],
                                   **{k: after[k] for k in [*CHECKS, "word_recall"]}}, ensure_ascii=False) + "\n")
    say(f"Answers after training:  {tuned_rates}")
    say(f"Example reply: {rows[0]['reply'][:200]!r}")
    if not ok:
        say("WARNING: this adapter's answers fail the checks (see answers.jsonl): don't use it, whatever its "
            "validation loss.")
    log.close()
    del model, optimizer
    torch.cuda.empty_cache()
    save_curve(out_dir, name, train_loss, val_loss)
    return {"run": name, **s, "start_val_loss": round(first, 4), "best_val_loss": round(best, 4),
            "best_iteration": best_iter, "last_iteration": val_loss[-1][0], "stopped_early": int(stopped_early),
            "minutes": round((time.time() - started) / 60, 1),
            **{f"base_{k}": v for k, v in base_rates.items()}, **tuned_rates, "answers_ok": int(ok),
            "dev_pass_rate": "", "dev_answer_correct": ""}


# ---------- outputs ----------

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def save_curve(out_dir, name, train_loss, val_loss):
    with (out_dir / "losses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "split", "loss"])
        writer.writerows([(i, "train", round(v, 4)) for i, v in train_loss] +
                         [(i, "valid", round(v, 4)) for i, v in val_loss])
    plt = pyplot()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    if train_loss:
        ax.plot(*zip(*train_loss), label="train", color=COLORS[0], linewidth=1.2, alpha=0.8)
    ax.plot(*zip(*val_loss), label="validation", color=COLORS[1], linewidth=2, marker="o", markersize=4)
    best_iter, best_val = min(val_loss, key=lambda point: point[1])
    ax.axvline(best_iter, color="#666666", linestyle="--", linewidth=1)
    ax.annotate(f"best {best_val:.3f} @ {best_iter}", (best_iter, best_val), textcoords="offset points",
                xytext=(6, 10), fontsize=9, color="#666666")
    ax.set(xlabel="Iteration (examples)", ylabel="Loss")
    ax.set_title(f"Writer LoRA (GPU): {name}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "curve.png", dpi=150)
    plt.close(fig)


def load_summary():
    path = RESULTS / "summary.csv"
    if not path.exists():
        return {}
    with path.open() as file:
        return {row["run"]: row for row in csv.DictReader(file)}


def save_summary(rows):
    ordered = sorted(rows.values(), key=lambda r: float(r["best_val_loss"]))
    with (RESULTS / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    plt = pyplot()
    if plt is None:
        return
    runs = sorted(rows.values(), key=lambda r: r["run"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, row in enumerate(runs):
        with (RESULTS / row["run"] / "losses.csv").open() as file:
            points = [(int(r["iteration"]), float(r["loss"])) for r in csv.DictReader(file) if r["split"] == "valid"]
        ax.plot(*zip(*points), marker="o", markersize=3, linewidth=1.5, label=row["run"], color=COLORS[i % 8])
    ax.set(xlabel="Iteration (examples)", ylabel="Validation loss")
    ax.set_title("Writer LoRA (GPU): validation loss by setting", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "curves.png", dpi=150)
    plt.close(fig)

    # answers.png: the answer checks, base model vs each run
    labels = ["Finishes\nby itself", "No thinking\nout loud", "NOT_IN_MANUAL\nright", "Cites [n]\nin answers"]
    series = {"base model": [float(runs[0][f"base_{c}"] or 0) for c in CHECKS]}
    series.update({r["run"]: [float(r[c] or 0) for c in CHECKS] for r in runs})
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    width = 0.8 / len(series)
    for i, (name, values) in enumerate(series.items()):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(labels))]
        ax.bar(xs, values, width * 0.92, label=name, color=COLORS[i % 8], edgecolor="white")
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(f"Writer LoRA (GPU): answer checks on {ANSWER_CHECKS} validation examples", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.16))
    fig.tight_layout()
    fig.savefig(RESULTS / "answers.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- main ----------

def main():
    global RESULTS, RUNS_DIR
    parser = argparse.ArgumentParser(description="Writer LoRA training on a CUDA GPU.")
    parser.add_argument("--model", default=HF_MODEL)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--layers", type=int, nargs="+", default=[16, 24, 32],
                        help="last N decoder layers to adapt, one run each (Qwen3.5-4B has 32)")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--rank", type=int, nargs="+", default=[8], help="LoRA rank(s), one run each")
    parser.add_argument("--results", type=Path, default=RESULTS, help="summary, curves and logs")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="trained adapters")
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    parser.add_argument("--rerun", action="store_true", help="retrain runs that already finished")
    parser.add_argument("--quick", action="store_true",
                        help="one 10-iteration run on 4 validation examples, with 3 answer checks")
    args = parser.parse_args()
    args.iters, args.eval_every, args.patience = None, EVAL_EVERY, PATIENCE
    n_checks = ANSWER_CHECKS
    RESULTS, RUNS_DIR = args.results, args.runs
    if args.quick:
        RESULTS, RUNS_DIR = Path("results/lora_writer_cluster2_quick"), Path("models/lora_runs_cluster2_quick")
        args.iters, args.eval_every, args.patience, n_checks = 10, 5, 99, 3
        args.layers, args.rank = args.layers[:1], args.rank[:1]
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found: run this on a GPU node (see src/training/cluster/train_writer.sbatch).")
    RESULTS.mkdir(parents=True, exist_ok=True)

    from transformers import AutoConfig, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_examples, valid_examples = read_split(args.data, "train"), read_split(args.data, "valid")
    check_tokenizer(tokenizer, args.data, train_examples[0])
    config = AutoConfig.from_pretrained(args.model)
    total_layers = getattr(getattr(config, "text_config", config), "num_hidden_layers")
    too_many = [n for n in args.layers if n > total_layers]
    if too_many:
        raise SystemExit(f"{args.model} has {total_layers} decoder layers, so --layers {too_many} isn't possible "
                         f"(use at most {total_layers}).")

    train_set = [to_tensors(e) for e in train_examples]
    valid_part = valid_examples[:4] if args.quick else valid_examples
    valid = [to_tensors(e) for e in valid_part]
    checks = answer_examples(valid_examples, n_checks)
    lengths = [ids.shape[1] for ids, _ in train_set + valid]
    longest_reply = max(len(e["completion_ids"]) for e in train_examples + valid_examples)
    print(f"{len(train_set)} train / {len(valid)} valid examples; tokens per example: median "
          f"{sorted(lengths)[len(lengths) // 2]}, longest {max(lengths)}; longest reply {longest_reply} tokens "
          f"(the assistant allows {REPLY_TOKENS}); {len(checks)} answer checks per run", flush=True)
    if longest_reply > REPLY_TOKENS:
        print(f"WARNING: some training replies are longer than the assistant's {REPLY_TOKENS}-token limit.")

    summary = {} if args.quick else load_summary()
    for layers, rank in [(layers, rank) for layers in args.layers for rank in args.rank]:
        s = setting(args.lr, rank=rank, layers=layers, optimizer=args.optimizer)
        name = run_name(s)
        if name in summary and not args.rerun and (RUNS_DIR / name / "adapter_config.json").exists():
            print(f"{name}: already trained (best validation loss {summary[name]['best_val_loss']})")
            continue
        summary[name] = train(s, train_set, valid, checks, tokenizer, args)
        save_summary(summary)
    print("\nBest validation loss first (answers_ok = the answer checks passed):")
    for row in sorted(summary.values(), key=lambda r: float(r["best_val_loss"])):
        print(f"  {row['run']:28} val {float(row['best_val_loss']):.4f} at {row['best_iteration']:>4}   "
              f"answers_ok {row['answers_ok']}  finished {row['finished']}  no_thinking {row['no_thinking']}  "
              f"abstain_right {row['abstain_right']}  cited {row['cited']}")
    print(f"\nBring back {RESULTS}/ and {RUNS_DIR}/ to the Mac, then run import_cluster_runs.py.")


if __name__ == "__main__":
    main()
