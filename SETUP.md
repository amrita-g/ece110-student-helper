# Setup Instructions

Run these commands from the `ece110-student-helper` repository root. The local Qwen backend uses MLX on Apple Silicon. Use Python 3.11, the version used for local development. The first run needs internet access to cache the public Hugging Face model and retrieval weights. Chat and evaluation do not require a hosted inference API or API key.

## Install the local environment

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Use an existing `.venv` if it already has the project dependencies.

## Chat with the base model

```bash
.venv/bin/python -B src/rag/chat.py --model mlx-community/Qwen3.5-4B-MLX-4bit
```

Pick Lab 1 and ask `In the hub and spoke network for the XBee exercise, what is the hub?` to try a cited answer. Use `/lab N` to switch labs, `/reset` to clear the conversation, and `quit` to exit. Once the models are cached, you can prefix the command with `HF_HUB_OFFLINE=1`. If the reranker cannot load in offline mode, retry with internet access and without that prefix.

## Run the 42-question development evaluation

```bash
.venv/bin/python -B -m src.evaluation.evaluate_assistant assistant \
  --model mlx-community/Qwen3.5-4B-MLX-4bit --out-dir results/local_dev_eval
```

The evaluation writes a summary and per-question results. Use a different output folder for a new run, or add `--rerun` to refresh an existing output. Saved [base and LoRA evaluation outputs](results/6_lora_writer/) are available for inspection without running MLX or accessing the training cluster.

## Course materials and training

The course-material manifest is `data/course_materials/manifest.csv`. The active assistant uses the indexed section chunks in `data/course_materials/`. The page and section preprocessing scripts live in `src/rag/`.

See [cluster training and evaluation](docs/TRAINING_STEPS.md) for LoRA reproduction. The cluster dependencies are listed in `src/training/cluster/requirements.txt`.
