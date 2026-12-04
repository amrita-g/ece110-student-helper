"""Bring the cluster's LoRA runs into the Mac pipeline, so run_sft.py --stage task can evaluate them.

train_lora_cluster.py saves PyTorch/PEFT adapters trained on the full-precision Qwen3.5-4B. The assistant runs
the 4-bit MLX model, so each adapter is converted to MLX's adapter format (same weights, different names and
layout; nothing is merged into the model, so the worker keeps the base model for the checks):
    PEFT  ...layers.28.mlp.down_proj.lora_A.weight  [rank, in]   ->  MLX  ...layers.28.mlp.down_proj.lora_a  [in, rank]
    PEFT  ...layers.28.mlp.down_proj.lora_B.weight  [out, rank]  ->  MLX  ...layers.28.mlp.down_proj.lora_b  [rank, out]
    scale: PEFT alpha / rank  ->  MLX lora_parameters.scale
Every converted adapter is loaded into the MLX model to check that each weight has a place and the right shape.
Then the 4-bit MLX model with the adapter writes answers to a few validation examples, from exactly the prompt
the assistant sends (chat_format.writer_prompt), with the assistant's 300-token limit. They are scored like on the
cluster (finishes by itself, no thinking out loud, NOT_IN_MANUAL right, cites [n]) and saved to
results/6_lora_writer/gpu_<run>/mac_answers.jsonl; an adapter that fails is not imported for stage B. This catches a
conversion mistake or a 4-bit model that behaves differently from the full-precision one in a minute, not after
an hour of stage B.

Copy the cluster's results/lora_writer_cluster2/ and models/lora_runs_cluster2/ into this project (same paths),
then:
    .venv-sft/bin/python src/training/import_cluster_runs.py
    .venv-sft/bin/python src/training/run_sft.py --stage task       # stage B: dev-set pass rate, picks the winner
Check an adapter already in models/lora_runs/ again:
    .venv-sft/bin/python src/training/import_cluster_runs.py --check models/lora_runs/gpu_<run>
Each run gets the prefix gpu_ (models/lora_runs/gpu_<run>/, results/6_lora_writer/gpu_<run>/) and a row in
results/6_lora_writer/summary.csv, next to any runs trained on the Mac.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
import run_sft  # noqa: E402
from chat_format import encode, writer_prompt  # noqa: E402

CLUSTER_RESULTS = Path("results/lora_writer_cluster2")
CLUSTER_RUNS = Path("models/lora_runs_cluster2")
PEFT_KEY = re.compile(r"layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")
REPLY_TOKENS = 300      # the assistant's limit (mlx_worker.py)
MAC_CHECKS = 6          # validation examples answered per adapter: 4 answers, 2 NOT_IN_MANUAL
NOT_IN_MANUAL = "NOT_IN_MANUAL"


def check_answers(adapter_dir, n=MAC_CHECKS):
    """Answers from the 4-bit MLX model + adapter on a few validation examples, through the assistant's prompt.
    Returns (rows, passed)."""
    with (run_sft.DATA / "valid.jsonl").open(encoding="utf-8") as file:
        valid = [json.loads(line) for line in file if line.strip()]
    answers = [e for e in valid if e["messages"][-1]["content"] != NOT_IN_MANUAL]
    abstains = [e for e in valid if e["messages"][-1]["content"] == NOT_IN_MANUAL]
    examples = answers[:n - n // 3] + abstains[:n // 3]
    model, tokenizer = load(run_sft.MODEL, adapter_path=str(adapter_dir))
    rows = []
    for example in examples:
        messages, reference = example["messages"][:-1], example["messages"][-1]["content"]
        prompt = encode(tokenizer, writer_prompt(tokenizer, messages))
        if "prompt_ids" in example and prompt != example["prompt_ids"]:
            raise SystemExit("The assistant's prompt differs from the training prompt for the same example: "
                             "the data is out of date or chat_format.py changed. Rebuild the data and retrain.")
        reply = generate(model, tokenizer, prompt=prompt, max_tokens=REPLY_TOKENS, sampler=make_sampler(temp=0))
        finished = len(tokenizer.encode(reply, add_special_tokens=False)) < REPLY_TOKENS
        expect_abstain = reference.strip() == NOT_IN_MANUAL
        rows.append({"reference": reference, "reply": reply, "finished": finished,
                     "no_thinking": not ("<think>" in reply or "</think>" in reply
                                         or reply.lstrip().lower().startswith("thinking")),
                     "abstain_right": (NOT_IN_MANUAL in reply) == expect_abstain,
                     "cited": None if expect_abstain else bool(re.search(r"\[\d+\]", reply))})
    del model
    def rate(key):
        values = [r[key] for r in rows if r[key] is not None]
        return sum(values) / max(len(values), 1)
    passed = rate("finished") >= 0.8 and rate("no_thinking") == 1 and rate("abstain_right") >= 0.66
    print(f"  Mac answer check ({len(rows)} examples): finished {rate('finished'):.0%}, no thinking "
          f"{rate('no_thinking'):.0%}, NOT_IN_MANUAL right {rate('abstain_right'):.0%}, cited {rate('cited'):.0%}"
          f"  -> {'OK' if passed else 'FAILED'}")
    print(f"  Example reply: {rows[0]['reply'][:160]!r}")
    return rows, passed


def data_fingerprint(data_dir):
    digest = hashlib.sha256()
    for split in ("train", "valid"):
        digest.update((data_dir / f"{split}.jsonl").read_bytes())
    return digest.hexdigest()[:16]


def convert(run_dir, peft_config):
    """MLX adapter weights and config from one PEFT adapter folder."""
    weights = mx.load(str(run_dir / "adapter_model.safetensors"))
    rank, alpha = peft_config["r"], peft_config["lora_alpha"]
    converted, layers, keys = {}, set(), set()
    for name, value in weights.items():
        match = PEFT_KEY.search(name)
        if not match:
            raise SystemExit(f"{run_dir}: unexpected weight {name}")
        layer, key, which = int(match[1]), match[2], match[3].lower()
        converted[(layer, key, which)] = value.T   # PyTorch stores [out, in]; MLX multiplies x @ a @ b
        layers.add(layer)
        keys.add(key)
    return converted, {"rank": rank, "scale": alpha / rank, "dropout": 0.0, "keys": sorted(keys)}, min(layers)


def place(converted, lora_parameters, lowest_layer):
    """Load the MLX model, add LoRA layers like load_adapters does, and give every converted weight its full
    MLX name, checking it exists and has the right shape. Returns (weights by MLX name, num_layers)."""
    model, _ = load(run_sft.MODEL)
    total = len(model.layers)
    num_layers = total - lowest_layer
    linear_to_lora_layers(model, num_layers, lora_parameters)
    params = dict(tree_flatten(model.parameters()))
    by_suffix = {}
    for name in params:
        match = re.search(r"layers\.(\d+)\.(.+)\.lora_([ab])$", name)
        if match:
            by_suffix[(int(match[1]), match[2], match[3])] = name
    weights, problems = {}, []
    for where, value in converted.items():
        name = by_suffix.get(where)
        if name is None:
            problems.append(f"no LoRA layer for layers.{where[0]}.{where[1]} in the MLX model")
        elif tuple(params[name].shape) != tuple(value.shape):
            problems.append(f"{name}: shape {tuple(value.shape)} but the MLX model expects {tuple(params[name].shape)}")
        else:
            weights[name] = value
    missing = set(by_suffix) - set(converted)
    if missing:
        problems.append(f"{len(missing)} MLX LoRA weights have no trained value, e.g. {sorted(missing)[0]}")
    if problems:
        raise SystemExit("The adapter doesn't fit the MLX model:\n" + "\n".join(f"  - {p}" for p in problems[:10]))
    return weights, num_layers


def main():
    parser = argparse.ArgumentParser(description="Convert the cluster's PEFT adapters to MLX and add them to stage B.")
    parser.add_argument("--results", type=Path, default=CLUSTER_RESULTS)
    parser.add_argument("--runs", type=Path, default=CLUSTER_RUNS)
    parser.add_argument("--prefix", default="gpu2_")
    parser.add_argument("--check", type=Path, help="only write test answers with this MLX adapter folder")
    args = parser.parse_args()
    if args.check:
        check_answers(args.check)
        return

    with (args.results / "summary.csv").open() as file:
        cluster_rows = list(csv.DictReader(file))
    summary = run_sft.load_summary()
    local_data = data_fingerprint(run_sft.DATA)
    format_file = run_sft.DATA / run_sft.FORMAT_FILE
    for row in cluster_rows:
        name, new_name = row["run"], args.prefix + row["run"]
        run_dir = args.runs / name
        if not (run_dir / "adapter_model.safetensors").exists():
            print(f"{name}: no adapter in {run_dir}, skipped")
            continue
        trained = json.loads((args.results / name / "config.json").read_text())
        converted, lora_parameters, lowest = convert(run_dir, json.loads((run_dir / "adapter_config.json").read_text()))
        weights, num_layers = place(converted, lora_parameters, lowest)

        out = run_sft.RUNS_DIR / new_name
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        mx.save_safetensors(str(out / "adapters.safetensors"), weights)
        (out / "adapter_config.json").write_text(json.dumps({
            "model": run_sft.MODEL, "fine_tune_type": "lora", "num_layers": num_layers,
            "lora_parameters": lora_parameters, "trained_on": trained["model"], "trained_with": "PyTorch + PEFT",
            "gpu": trained.get("gpu", ""), "data_fingerprint": trained["data_fingerprint"],
        }, indent=2))
        if trained["data_fingerprint"] == local_data and format_file.exists():
            shutil.copy(format_file, out / run_sft.FORMAT_FILE)
        else:
            print(f"WARNING: {name} was trained on different data than {run_sft.DATA} has now, so its writer "
                  "format can't be confirmed (evaluate_assistant.py will warn).")
        shutil.copytree(args.results / name, run_sft.RESULTS / new_name, dirs_exist_ok=True)
        print(f"{name} -> {out}")
        if row.get("answers_ok") == "0":
            print("  The cluster's answer check failed for this run (see answers.jsonl): not added to stage B.")
            continue
        rows, passed = check_answers(out)
        with (run_sft.RESULTS / new_name / "mac_answers.jsonl").open("w", encoding="utf-8") as file:
            file.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        if not passed:
            print("  The Mac answer check failed (see mac_answers.jsonl): not added to stage B.")
            continue
        summary[new_name] = {**row, "run": new_name, "learning_rate": float(row["learning_rate"]),
                             "rank": int(row["rank"]), "layers": int(row["layers"]),
                             "best_val_loss": float(row["best_val_loss"])}
        print(f"{name} -> {out}  ({len(weights)} weights, last {num_layers} layers, rank {lora_parameters['rank']}, "
              f"val loss {float(row['best_val_loss']):.4f})")
    run_sft.save_summary(summary)
    print(f"\nUpdated {run_sft.RESULTS / 'summary.csv'}. Next: .venv-sft/bin/python src/training/run_sft.py --stage task")


if __name__ == "__main__":
    main()
