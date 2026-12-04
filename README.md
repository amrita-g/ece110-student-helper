# ECE 110 AI Student Helper

A local AI tutor for Duke ECE 110 labs. It helps students interpret lab materials, troubleshoot their work, and get hints for graded tasks.

## What it Does

Students select their current lab and ask questions in a terminal chat. The assistant searches the selected lab and earlier labs, reranks relevant passages, and uses Qwen3.5-4B to generate grounded replies with citations. It remembers follow-up context, asks for clarification when needed, and offers a guided next step when students request a graded solution.

## Quick Start

Install the environment using [SETUP.md](SETUP.md), then run this from the repository root on an Apple Silicon Mac:

```bash
.venv/bin/python -B src/rag/chat.py --model mlx-community/Qwen3.5-4B-MLX-4bit
```

Choose Lab 1 to try this question. This sample is from the saved [base-model evaluation, row T003](results/4_assistant_iterations/dev42/3_final_base/assistant.csv).

> **Student:** In the hub and spoke network for the XBee exercise, what is the hub?  
> **Assistant:** The hub in the hub and spoke network is the XBee located at the Teaching Assistant (TA) bench [1].  
> **Source [1]:** Lab 1.pdf, p. 16, §7.2.3, “XBee Communication Networks”

## Video Links

- Demo video — direct link pending.
- Technical walkthrough — direct link pending.

## Evaluation

The interactive assistant uses the **base Qwen3.5-4B writer**. On the same 42-question development set, it passed eight more questions than the strongest scored cluster LoRA writer.

| Writer | Overall pass rate | Direct-answer correctness |
|---|---:|---:|
| Base Qwen3.5-4B | 33/42 (78.6%) | 83.3% |
| Best scored cluster LoRA writer (rank 8, 32 layers, Adam, learning rate `5e-5`) | 25/42 (59.5%) | 50.0% |

[Base results](results/6_lora_writer/base_dev_eval/summary.csv) · [LoRA results](results/6_lora_writer/gpu2_lr5e-05_r8_l32_adam/dev_eval/summary.csv) · [Sweep summary](results/6_lora_writer/summary.csv) · [Comparison chart](results/6_lora_writer/stage_b.png) · [Cluster training log](results/6_lora_writer/gpu2_lr5e-05_r8_l32_adam/log.txt) · [Training steps](docs/TRAINING_STEPS.md)

- **General lab-manual benchmark:** the base assistant passed 47/50 (94.0%). See the [general benchmark summary](results/4_assistant_iterations/general50/4_final_base_and_lora/summary.csv).
- **Retrieval:** reranking raised Hit@1 from 83.3% to 96.7% on 30 questions. Mean search time increased from about 7.5 ms to 874 ms. See the [reranker comparison](results/2_retrieval/retrieval_summary_general_lab_manual_questions.csv) and [earlier chunking and search experiments](docs/RETRIEVAL_EVALUATION.md).
- **Conversation:** 18/23 turns passed the combined answer-and-memory check. See the [conversation summary](results/5_conversation_memory/summary.csv).

The reported pass rates use the repository’s automatic grader. The trained LoRA adapters are in `models/lora_runs/` (see [models/README.md](models/README.md)). Earlier LoRA artifacts are in `src/experiments/legacy-lora/`.

## Individual Contributions

- **Amrita Ganeriwalla:** Evaluated the lab assistant, reviewed failed responses, and worked on the model’s answerability and clarification behavior. Ran the local Socratic LoRA experiments and organized the final comparison evidence.
- **Project partner [name pending]:** Ran the GPU-cluster LoRA fine-tuning experiments and evaluated the trained writer against the base-model results.
