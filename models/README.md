# Models

Only one trained file is needed to run the assistant. The writer is the base Qwen3.5-4B (MLX 4-bit), downloaded
from Hugging Face, with **no adapter**: no LoRA beat it (see [results/7_lora_sweeps](../results/7_lora_sweeps)).

| File / folder | What it is | Needed? |
|---|---|---|
| `answerability.joblib` | The answer-or-abstain gate (logistic regression on search features), made by `src/training/train_answerability.py` | **Yes**: the shipped assistant uses it |
| `lora_runs/gpu3_lr5e-05_r{4,8,16,32,64}_l32_adam/` | Round 3: the rank sweep, trained with the same prompt as the base model (all 32 layers, lr 5e-5, scale 20). Sweep pass rates 0.80 / 0.82 / 0.78 / 0.75 / 0.48 vs base 0.87 | To rerun the sweeps (`src/training/lora_sweeps.py`). Ranks 16, 32 and 64 (130–520 MB) are too big for GitHub and are kept locally only |
| `lora_runs/gpu2_lr5e-05_r8_l{16,24,32}_adam/` | Round 2, layer sweep 16 / 24 / 32 (16 abstained on almost everything; dev42 0.524 / 0.595 for 24 / 32). Trained with the older prompt (extra NOT_IN_MANUAL instruction) | History only: their format fingerprint no longer matches the current prompt |
| `lora_scale_sweep/` | Made by `lora_sweeps.py`: copies of the rank-8 config at scales 0–20, each pointing to the rank-8 weights | No: recreated on each sweep run |

The committed weights are in the three `gpu2_*` folders and the rank-4 and rank-8 `gpu3_*` folders. All listed run folders have `adapter_config.json` and `writer_format.json`. The rank-16, rank-32, and rank-64 `gpu3_*` folders contain these files only. The [saved rank and scale results](../results/7_lora_sweeps/) cover all ranks.

The weights are converted from the cluster's PyTorch format to MLX by `src/training/import_cluster_runs.py`.
`writer_format.json` records the training prompt fingerprint, which `run_sft.py` validates before scoring a run.
Every adapter file is named `adapters.safetensors`, so the folder name is what tells them apart:
`gpu2_` / `gpu3_` = round 2 / 3, `lr` = learning rate, `r` = rank, `l` = number of layers adapted, then the optimizer.

`run_sft.py` would copy a winner to `models/writer-lora/` only if it beat the base model, so that folder doesn't exist.

## Earlier checkpoints

Round-1 logs and scores are in [`results/6_lora_writer/`](../results/6_lora_writer/). Earlier Socratic configs and experiment files are in the [legacy archive](../src/experiments/legacy-lora/).
