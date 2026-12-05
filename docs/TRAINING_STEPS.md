# From memory test to fine-tuned writer: steps 1–5

Run local commands from the repository root, `ece110-student-helper`. Each step saves CSV files and PNG charts for the report.
Charts need matplotlib in the normal environment (once):

```bash
.venv/bin/pip install matplotlib==3.11.2
```

---

## Step 1 — Test conversation memory (base model)

`data/validation/conversation_tests.jsonl` has 11 conversations (23 turns). They cover follow-ups,
answers to a clarifying question, new topics, off-topic messages and graded-work requests in the middle
of a chat. Every turn is scored twice:

- **answer:** the same grader as the other evaluations;
- **memory:** did the assistant use the conversation when it should, and only then?

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_conversations
```

Results go to `results/5_conversation_memory/`:

- `assistant.csv`: one row per turn;
- `summary.csv`;
- `pass_by_role.png`: pass rate per kind of turn;
- `turns_assistant.png`: every conversation, turn by turn.

Read the failing rows in `assistant.csv`. If you disagree with an automatic grade, put 1 or 0 in `human_pass`,
then rebuild the summary and charts:

```bash
.venv/bin/python -B -m src.evaluation.evaluate_conversations --summary
```

**Weak spots to look for.** These are known from reading the code; the test shows whether they matter:

- **C05, C06:** a short new question (6 words or fewer) right after another question is treated as a
  follow-up. That skips the off-topic check and the answer/abstain gate.
- **C08:** a follow-up without a pronoun ("which ones are left…") is treated as a new question.

Fix what fails, re-run step 1, and only then go on. Any later change to memory means retraining.

---

## Step 2 — Freeze the writer's input format

The adapter learns the exact input it is trained on. `writer_format()` in `src/rag/assistant.py` gives a
fingerprint of everything that shapes that input:

- the writer prompt;
- the message layout and memory block;
- the follow-up rule;
- the number of passages, search mode, reranker, abbreviations and memory length.

Print the fingerprint:

```bash
.venv/bin/python -B -c "import sys; sys.path.insert(0, 'src/rag'); from assistant import writer_format; print(writer_format()['fingerprint'])"
```

How it's enforced:

- Step 4 saves the fingerprint next to the training data (`data/train/writer/writer_format.json`).
- Every adapter keeps a copy.
- `run_sft.py` refuses to train on data with an old fingerprint.
- Evaluating an adapter whose fingerprint differs from the code prints a WARNING.

From here on, don't edit those parts. If you must, redo steps 4 and 5.

---

## Step 3 — Base-model numbers to beat

Use new output folders so these are the final "before fine-tuning" numbers. If a folder already holds
results for a configuration, that configuration is skipped.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_assistant assistant --model mlx-community/Qwen3.5-4B-MLX-4bit --out-dir results/4_assistant_iterations/dev42/3_final_base
```

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_assistant assistant --model mlx-community/Qwen3.5-4B-MLX-4bit --test-file data/extra_testing_material/general_lab_manual_questions.jsonl --out-dir results/4_assistant_iterations/general50/4_final_base_and_lora
```

Each folder gets `summary.png`: pass rate by expected behavior. The memory numbers from step 1 are the third
baseline.

Optional, for the report's comparison table, add the ablations to the same command, before `--model`:

```text
no_rag rag_only assistant_no_rerank
```

---

## Step 4 — Rebuild the training data

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.training.build_sft_data
```

By default there's no length limit: the cluster GPU can handle every example. Results in `data/train/writer/`:

- `train.jsonl`, `valid.jsonl`, `stats.json`;
- `writer_format.json`;
- `lengths.png`: tokens per example;
- `composition.png`: answers vs NOT_IN_MANUAL, and single questions vs follow-ups vs clarifications.

(For training on the Mac instead, add `--max-tokens 2600`.)

---

## Step 5 — Train on the cluster, pick the winner on the Mac

### 5a. Upload 5 files (one command)

Replace `NETID@CLUSTER` with your login, and `ece110` with any folder name you like there:

```bash
rsync -avR data/train/writer/train.jsonl data/train/writer/valid.jsonl src/training/train_lora_cluster.py src/training/cluster/ NETID@CLUSTER:ece110/
```

`-R` keeps the same folder layout, so no paths need changing.

### 5b. Set up once, on the cluster

Run these on the cluster's login node. Your cluster may first need `module load python` or
`module load cuda`: check its docs.

```bash
cd ece110 && python3 -m venv .venv-cluster && source .venv-cluster/bin/activate && pip install -r src/training/cluster/requirements.txt
```

Download the model (about 9 GB) on the login node, because compute nodes may have no internet:

```bash
hf download Qwen/Qwen3.5-4B
```

Then open `src/training/cluster/train_writer.sbatch` and set the partition / GPU lines for your cluster.

### 5c. Quick check (about 2 minutes), then the full search

```bash
sbatch src/training/cluster/train_writer.sbatch --quick
```

```bash
tail -f slurm-*.out
```

If the quick run finishes, start the full search. It has 3 runs (16, 24 and 32 layers; rank 8, learning rate 5e-5);
each run ends early once validation loss stops improving. (Round 1 swept 7 settings of learning rate, rank,
layers and optimizer, but with the prompt bug; see results/6_lora_writer.)

```bash
sbatch src/training/cluster/train_writer.sbatch
```

On the cluster, `results/lora_writer_cluster2/` collects:

- `summary.csv`;
- `curves.png`: all validation curves together;
- `<run>/curve.png`: each run's training and validation curves.

### 5d. Bring the results back on the Mac from the repository root

```bash
rsync -avR NETID@CLUSTER:ece110/./results/lora_writer_cluster2 NETID@CLUSTER:ece110/./models/lora_runs_cluster2 .
```

### 5e. Convert to MLX, then stage B

The import converts each PyTorch adapter to MLX and checks every weight against the 4-bit model.

```bash
.venv-sft/bin/python src/training/import_cluster_runs.py
```

Stage B scores the 3 runs with the lowest validation loss on the 42 dev questions, next to the base model.
The best one becomes `models/writer-lora`, but only if it beats the base model. None did (best: 32 layers, 0.595 vs 0.786),
so there is no `models/writer-lora`; the commands below use the best run directly.

```bash
.venv-sft/bin/python src/training/run_sft.py --stage task
```

Stage B also draws `results/6_lora_writer/stage_b.png`: pass rate, correct answers and "manual doesn't cover
it", per run vs the base model.

(To test the import with the quick run first, add
`--results results/lora_writer_cluster2_quick --runs models/lora_runs_cluster2_quick`.)

### 5f. Final comparison: once, on the held-out sets

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_assistant assistant_lora --adapter models/lora_runs/gpu2_lr5e-05_r8_l32_adam --model mlx-community/Qwen3.5-4B-MLX-4bit --test-file data/extra_testing_material/general_lab_manual_questions.jsonl --out-dir results/4_assistant_iterations/general50/4_final_base_and_lora
```

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m src.evaluation.evaluate_conversations assistant_lora --adapter models/lora_runs/gpu2_lr5e-05_r8_l32_adam --out-dir results/5_conversation_memory
```

The first command adds `assistant_lora` to that folder's `summary.png`, next to the base model.
The conversation command adds `assistant_lora` to the same `pass_by_role.png`, next to the base model.

### 5g. Round 3: rank and scale sweeps (adapter as the only difference)

Rounds 1–2 gave the LoRA writer an extra "reply NOT_IN_MANUAL" instruction and a different reply limit from the
base model. Both now get the same prompt (`ANSWER_PROMPT`) and the same 512-token limit, so the training data was
rebuilt (step 4) and the adapters retrained. On the cluster, after the quick check:

```bash
nohup python -u src/training/train_lora_cluster.py --layers 32 --rank 4 8 16 32 64 --results results/lora_writer_cluster3 --runs models/lora_runs_cluster3 > train3.log 2>&1 &
```

Bring `results/lora_writer_cluster3/` and `models/lora_runs_cluster3/` back into the repository, then on the Mac:

```bash
.venv-sft/bin/python src/training/import_cluster_runs.py --results results/lora_writer_cluster3 --runs models/lora_runs_cluster3 --prefix gpu3_
```

```bash
nohup .venv/bin/python -B src/training/lora_sweeps.py all > lora_sweeps.log 2>&1 &
```

Results, including the scale-0 check: `results/7_lora_sweeps/` (see results/README.md, section 7).

---

## Every chart

| Step | File | Shows |
|---|---|---|
| 1 | `results/5_conversation_memory/pass_by_role.png` | memory: turns passed per kind of turn, base vs LoRA |
| 1 | `results/5_conversation_memory/turns_<config>.png` | every conversation, turn by turn |
| 3 | `results/<folder>/summary.png` | pass rate by expected behavior, per configuration |
| 4 | `data/train/writer/lengths.png` | example lengths (what drives training memory) |
| 4 | `data/train/writer/composition.png` | what the training examples teach |
| 5 | `results/6_lora_writer/<run>/curve.png` | training and validation loss, best checkpoint marked |
| 5 | `results/6_lora_writer/curves.png` | validation loss of every setting |
| 5 | `results/6_lora_writer/stage_b.png` | dev-set results: fine-tuned writers vs base model |
| 5 | `results/4_assistant_iterations/general50/4_final_base_and_lora/summary.png` | final held-out comparison |
| 5g | `results/7_lora_sweeps/sweeps.png` | rank and scale sweeps vs the base model |
