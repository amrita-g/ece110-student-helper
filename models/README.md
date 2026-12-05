# Models

Only one trained file is needed to run the assistant. The writer is the base Qwen3.5-4B (MLX 4-bit), downloaded
from Hugging Face, with **no adapter**: no LoRA beat it (see [results/7_lora_sweeps](../results/7_lora_sweeps)).

| File / folder | What it is | Needed? |
|---|---|---|
| `answerability.joblib` | The answer-or-abstain gate (logistic regression on search features), made by `src/training/train_answerability.py` | **Yes**: the shipped assistant uses it |
| `lora_runs/gpu3_lr5e-05_r{4,8,16,32,64}_l32_adam/` | Round 3: the rank sweep, trained with the same prompt as the base model (all 32 layers, lr 5e-5, scale 20). Sweep pass rates 0.80 / 0.82 / 0.78 / 0.75 / 0.48 vs base 0.87 | To rerun the sweeps (`src/training/lora_sweeps.py`). Ranks 16, 32 and 64 (130–520 MB) are too big for GitHub and are kept locally only |
| `lora_runs/gpu2_lr5e-05_r8_l{16,24,32}_adam/` | Round 2, layer sweep 16 / 24 / 32 (16 abstained on almost everything; dev42 0.524 / 0.595 for 24 / 32). Trained with the older prompt (extra NOT_IN_MANUAL instruction) | History only: their format fingerprint no longer matches the current prompt |
| `lora_scale_sweep/` | Made by `lora_sweeps.py`: copies of the rank-8 config at scales 0–20, each pointing to the rank-8 weights | No: recreated on each sweep run |

Each LoRA folder holds `adapters.safetensors` (the weights, converted from the cluster's PyTorch format to MLX by
`src/training/import_cluster_runs.py`), `adapter_config.json` and `writer_format.json` (the prompt-format
fingerprint it was trained with; `run_sft.py` refuses adapters whose fingerprint doesn't match the current data).
Every adapter file is named `adapters.safetensors`, so the folder name is what tells them apart:
`gpu2_` / `gpu3_` = round 2 / 3, `lr` = learning rate, `r` = rank, `l` = number of layers adapted, then the optimizer.

`run_sft.py` would copy a winner to `models/writer-lora/` only if it beat the base model, so that folder doesn't exist.

## Removed: now in `_to_delete/to_delete_models/`

Nothing here is used. Safe to delete before submitting (549 MB).

| Folder | What it was | Why it's not needed |
|---|---|---|
| `writer-lora_stale_round1_l16/` | An old `models/writer-lora`: byte-identical to round 1's 16-layer run | Has the prompt bug (replies start with "Thinking Process"); loading it by mistake would give the 0.286 model |
| `lora_round1_prompt_bug/` | Round 1 cluster sweep (`gpu_*`: 7 settings of learning rate, rank, layers, Adam vs AdamW) | Trained with the prompt mismatch; all scored ~0.29. Their curves and scores stay in `results/6_lora_writer/gpu_*` |
| `cluster_exports_raw/` | The zips brought back from the cluster (`cluster_results`, `cluster_results2`), plus the upload zip | Raw PyTorch copies of the adapters above; the MLX versions and the result files were already imported into `models/lora_runs/` and `results/6_lora_writer/` |
| `old_socratic_lora/` | The earlier Socratic-tutor LoRA (`socratic-lora-v2`), its Mac sweep, and a copy of it that sat at the repository root (`adapters.safetensors`) | Belongs to the abandoned tutor pipeline; the current code never loads it |
