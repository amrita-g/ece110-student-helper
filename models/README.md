# Models

Only one trained file is needed to run the assistant. The writer is the base Qwen3.5-4B (MLX 4-bit), downloaded
from Hugging Face, with **no adapter**: no LoRA beat it (see [results/6_lora_writer](../results/6_lora_writer)).

| File / folder | What it is | Needed? |
|---|---|---|
| `answerability.joblib` | The answer-or-abstain gate (logistic regression on search features), made by `src/training/train_answerability.py` | **Yes**: the shipped assistant uses it |
| `lora_runs/gpu2_lr5e-05_r8_l32_adam/` | Best LoRA writer: round 2 (prompt fixed), 32 layers, rank 8, lr 5e-5. dev42 0.595, general50 0.92 (base: 0.786, 0.94) | Only to reproduce the LoRA results: `--adapter models/lora_runs/gpu2_lr5e-05_r8_l32_adam` |
| `lora_runs/gpu2_lr5e-05_r8_l24_adam/` | Round 2, 24 layers. dev42 0.524 | Evidence for the layer sweep |
| `lora_runs/gpu2_lr5e-05_r8_l16_adam/` | Round 2, 16 layers. Abstained on almost everything | Evidence for the layer sweep |

Each LoRA folder holds `adapters.safetensors` (the weights, converted from the cluster's PyTorch format to MLX by
`src/training/import_cluster_runs.py`), `adapter_config.json` and `writer_format.json` (the prompt-format
fingerprint it was trained with; `run_sft.py` refuses adapters whose fingerprint doesn't match the current data).
Every adapter file is named `adapters.safetensors`, so the folder name is what tells them apart:
`gpu2_` = round 2, `lr` = learning rate, `r` = rank, `l` = number of layers adapted, then the optimizer.

`run_sft.py` would copy a winner to `models/writer-lora/` only if it beat the base model, so that folder doesn't exist.

## Removed: now in `_to_delete/to_delete_models/`

Nothing here is used. Safe to delete before submitting (549 MB).

| Folder | What it was | Why it's not needed |
|---|---|---|
| `writer-lora_stale_round1_l16/` | An old `models/writer-lora`: byte-identical to round 1's 16-layer run | Has the prompt bug (replies start with "Thinking Process"); loading it by mistake would give the 0.286 model |
| `lora_round1_prompt_bug/` | Round 1 cluster sweep (`gpu_*`: 7 settings of learning rate, rank, layers, Adam vs AdamW) | Trained with the prompt mismatch; all scored ~0.29. Their curves and scores stay in `results/6_lora_writer/gpu_*` |
| `cluster_exports_raw/` | The zips brought back from the cluster (`cluster_results`, `cluster_results2`), plus the upload zip | Raw PyTorch copies of the adapters above; the MLX versions and the result files were already imported into `models/lora_runs/` and `results/6_lora_writer/` |
| `old_socratic_lora/` | The earlier Socratic-tutor LoRA (`socratic-lora-v2`), its Mac sweep, and a copy of it that sat at the repository root (`adapters.safetensors`) | Belongs to the abandoned tutor pipeline; the current code never loads it |
