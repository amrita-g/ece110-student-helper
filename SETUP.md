# Setup

Run every command from the repository root. The assistant runs entirely on your machine: there is no hosted API,
no API key and no account to create. The first run needs internet access to download the public models from
Hugging Face (about 3 GB in total); after that it works offline.

## Requirements

- **Chat and full evaluations:** an Apple Silicon Mac (M1 or later; 16 GB memory recommended), because the writer
  model runs with Apple MLX.
- **Everything else** (search, the answer/abstain gate, unit tests, retrieval and gate evaluations): any machine
  with Python 3.12.
- **LoRA training only:** a Linux machine with an NVIDIA GPU (we used a 24 GB A5000).

## 1. Install

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` installs MLX only on Apple Silicon Macs; on other machines the remaining steps except chat and
the full evaluations still work.

On a Mac, the model runs in a separate process. It uses `.venv-sft` if that folder exists, otherwise `.venv`. To use
the exact MLX versions all our results were made with, create `.venv-sft` as well (it needs only MLX):

```bash
python3 -m venv .venv-sft
```

```bash
.venv-sft/bin/python -m pip install mlx==0.32.5 mlx-lm==0.32.2
```

The LoRA scripts that run on the Mac (`import_cluster_runs.py`, `run_sft.py`) use `.venv-sft` too.

## 2. Chat with the assistant (Mac)

```bash
.venv/bin/python -B src/rag/chat.py --model mlx-community/Qwen3.5-4B-MLX-4bit
```

Pick Lab 1 and ask `In the hub and spoke network for the XBee exercise, what is the hub?` for a cited answer.
Commands: `/lab N` switches labs, `/reset` clears the conversation, `quit` exits. Add `--debug` to see the passages
found, the gate's decision and the raw model reply. Once the models are downloaded, you can put `HF_HUB_OFFLINE=1`
in front of any command to skip the online check.

The models load on first use: the BGE embedder and reranker (search) and Qwen3.5-4B 4-bit (about 2.5 GB).

## 3. Test without a Mac

The unit tests use a stand-in for the language model, so they need no MLX:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m unittest -v src.rag.test_assistant
```

Retrieval and answer/abstain gate evaluations (no language model):

```bash
.venv/bin/python -B -m src.evaluation.evaluate_retrieval_v2
```

```bash
.venv/bin/python -B -m src.evaluation.check_answerability
```

All saved results, including every model run, are in [results/](results/README.md) and can be inspected without
running anything.

## 4. Rerun the evaluations (Mac)

The assistant evaluator defaults to Qwen3.5-4B, the 42 validation questions, and `results/local_dev_eval/`. It writes `summary.csv`, `summary.png`, and per-question results. Use `--out-dir` to keep a new run separate.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_assistant assistant --model mlx-community/Qwen3.5-4B-MLX-4bit --out-dir results/my_dev_run
```

For a diagnostic run, add `--test-file data/diagnostic_data/general_lab_manual_questions.jsonl` and use a separate output folder such as `--out-dir results/my_general50_run`.

Conversation memory (11 multi-turn conversations):

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_conversations --out-dir results/my_conversation_run
```

To evaluate a LoRA writer, put `assistant_lora --adapter models/lora_runs/gpu3_lr5e-05_r8_l32_adam` (rank 8,
the lowest validation loss) in place of `assistant`. The rank and scale sweeps rerun with:

```bash
.venv/bin/python -B src/training/lora_sweeps.py all
```

They need all five `gpu3_*` adapters; the rank 16, 32 and 64 files are over GitHub's 100 MB limit and are not in
the repository. Their results are saved in [results/7_lora_sweeps](results/7_lora_sweeps).

## 5. Rebuild the data and models (optional)

Everything below is already built and saved in the repository.

| Step | Command |
|---|---|
| Split the lab manuals into section chunks | `.venv/bin/python src/rag/process_pdfs_sections.py` |
| Retrain the answer/abstain gate | `HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.train_answerability` |
| Build the LoRA training data | `HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data` |
| Train LoRA on the GPU cluster | `sbatch src/training/cluster/train_writer.sbatch` |
| Import the cluster runs (Mac) | `.venv-sft/bin/python src/training/import_cluster_runs.py` |

The lab manuals are listed in [data/course_materials/manifest.csv](data/course_materials/manifest.csv).
