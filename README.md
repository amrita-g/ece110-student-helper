# ECE 110 Lab Manual Assistant

A local assistant that answers Duke ECE 110 students' lab questions from the Lab 0–3 manuals, with citations.
It says when the manual doesn't cover a question, gives hints rather than answers for graded work, and runs fully
offline on a Mac.

## What it Does

A student picks their current lab and asks a question in a terminal chat. The assistant searches the lab manuals
with hybrid search (BGE embeddings + BM25), reranks the passages with a cross-encoder, and a trained
logistic-regression gate decides whether the manual actually answers the question. If it does, Qwen3.5-4B
(4-bit, MLX) writes a short answer that cites the passages; if not, the assistant says the manual doesn't cover it
and points the student to a TA. Guardrails decline off-topic questions, ask a clarifying question when a question
is vague, and turn requests for graded answers into hints. The assistant remembers the last few turns, so
follow-up questions work. We also fine-tuned the writer with LoRA on a GPU cluster and swept its rank and strength;
no setting beat the base model, so the assistant ships with the base model.

## Quick Start

On an Apple Silicon Mac, after installing the environment as described in [SETUP.md](SETUP.md):

```bash
.venv/bin/python -B src/rag/chat.py --model mlx-community/Qwen3.5-4B-MLX-4bit
```

Choose Lab 1, then ask a question. `/lab N` switches labs, `/reset` clears the conversation, `quit` exits.
Sample output (row T003 of the [saved evaluation](results/4_assistant_iterations/dev42/3_final_base/assistant.csv)):

> **Student:** In the hub and spoke network for the XBee exercise, what is the hub?  
> **Assistant:** The hub in the hub and spoke network is the XBee located at the Teaching Assistant (TA) bench [1].  
> **Source [1]:** Lab 1.pdf, p. 16, §7.2.3, "XBee Communication Networks"

No Mac? The saved results in [results/](results/README.md) can be inspected directly, and the unit tests run
without MLX (see [SETUP.md](SETUP.md)).

## Video Links

- Demo video: https://github.com/amrita-g/ece110-student-helper/blob/main/videos/short_video.mp4
- Technical walkthrough: https://github.com/amrita-g/ece110-student-helper/blob/main/videos/386_Technical_presentation.mp4
## Evaluation

A reply passes when it does what the question needs: answers correctly, says the manual doesn't cover it,
declines an off-topic question, asks for clarification, or gives a hint without the answer for graded work.
Question sets and the train / validation / test split are described in [data/README.md](data/README.md); every
experiment, with the files behind each number, is in [results/README.md](results/README.md).

**Final system** (base Qwen3.5-4B + reranker + trained gate):

| Evaluation | Result |
|---|---|
| Validation, 42 questions (`dev42`) | **33/42 (78.6%)** pass; 83.3% of direct answers correct |
| Diagnostic test set, 50 questions (`general50`) | **47/50 (94%)** |
| Conversation memory, 11 conversations / 23 turns | **18/23 turns (78%)** pass both the answer and the memory check |
| [Held-out test, 65 handwritten questions](results/8_held_out_test/summary.csv) | **53/65 (81.5%)** after review of seven replies; automatic score: **46/65 (70.8%)** |

**How we got there** (each step is an experiment in [results/](results/README.md)):

| Step | What we compared | Result |
|---|---|---|
| Writer model | Qwen3-1.7B, Gemma 4 E4B, Qwen3-4B, Qwen3.5-4B (same pipeline, dev42) | 0.41 → 0.48 → 0.55 → **0.62** |
| Ablation (Qwen3-4B, dev42) | One change at a time on the full assistant: answer/abstain gate off → score threshold → trained gate; then standard → strict prompt | gate 0.41 → 0.48 → **0.55**; prompt 0.55 → **0.62** |
| Baselines (Qwen3-4B, dev42) | Model alone; plain RAG (search + model, no gate or guardrails). Not one-change steps: plain RAG → full assistant also changes the prompt, search settings and checks | 0.10; 0.36 |
| Retrieval (30 questions) | hybrid search vs + cross-encoder reranker | Hit@1 **0.83 → 0.97** (search time 7 ms → 0.9 s) |
| Answer/abstain gate (held-out split) | fixed threshold → re-tuned threshold → logistic regression | balanced accuracy 0.65 → 0.82 → **0.85** (AUC 0.94) |
| Assistant iterations (dev42 / general50) | clarification questions, grader fix, fixes from error analysis | dev42 0.786; general50 0.66 → 0.74 → **0.94** |
| LoRA writer, first rounds (dev42) | 7-run sweep (learning rate, rank, layers, Adam vs AdamW), then a 16/24/32-layer sweep after fixing a chat-template mismatch | 0.29 → 0.60 (32 layers) vs base 0.79 |
| LoRA rank and scale sweeps (100 questions) | Same prompt and reply limit as the base model, so the adapter is the only difference: rank 4–64 at scale 20, then the rank-8 adapter at scale 0–20 | best rank (8) **0.82**, best scale (10) **0.85**, vs base **0.87** |

![LoRA rank and scale sweeps vs the base model on the 100-question sweep set](results/7_lora_sweeps/sweeps.png)

**LoRA failure modes.** Scale 0 reproduced the base model reply for
reply (100/100), confirming the adapter was the only difference. No setting beat the base model: every adapter
said "the manual doesn't cover it" correctly on all 17 such questions, but answered fewer of the 58 answerable
questions correctly (45 at rank 8 vs 51 for the base). Higher rank made this worse (rank 64: 12/58), and turning the
adapter down moved results back toward the base model without passing it. With about 200 training examples, a
third of them "not in manual", LoRA mostly taught the writer to be cautious. On the conversation set, the main
errors are new-topic and mid-chat off-topic turns, where the
assistant carried the previous topic over ([chart](results/5_conversation_memory/pass_by_role.png)). Scores come
from an automatic grader, which we checked by reading replies; short correct answers can still be marked wrong.

## Error Analysis

- **Retrieval scoring favored page chunks.** The original scorer matched evidence strings copied from page-based PDF extraction. Section chunks could contain the same evidence with different line breaks or formatting and still be scored as misses. We revised the matching to account for those differences. See [Retrieval Evaluation](docs/RETRIEVAL_EVALUATION.md).
- **False refusals were the most common held-out failure.** The tutor said the manual didn’t cover the question in **8 of the 12 failures**, even though the answer was in the manual. Short questions such as “What is IDC?” were among the misses. See the [failure breakdown](results/8_held_out_test/failures.png).

## Individual Contributions

We designed the system collaboratively, reviewed each other's implementations, and made final architectural decisions based on experimental results. The following describes the areas in which each team member took primary responsibility.

### Pegi

- Developed the GPU-cluster LoRA training, checkpoint import, and validation infrastructure.
- Diagnosed training–inference chat-template inconsistencies and conducted hyperparameter sweeps across learning rates, optimizers, layer counts, LoRA ranks, and adapter scales.
- Established controlled comparisons between the base and fine-tuned models, including the scale-0 equivalence check.
- Contributed to the trained answerability gate, cross-encoder reranking, and writer model comparisons.
- Wrote the section-based chunking of the lab manuals and the hybrid (BGE + BM25) search code.
- Added the guardrails' topic check and graded-work detector, with tests.
- Developed handwritten evaluation questions and established the train, validation, and test splits.
- Ran the final held-out test and reviewed the replies the automatic grader failed.
- Prepared the technical walkthrough slides, speaker notes, and summary result charts.
- Organized experimental artifacts and contributed to technical documentation and final model selection.

### Amrita

- Developed and iteratively refined response routing, answer/abstain behavior, clarification handling, and manual-evidence verification.
- Experimented with answerability thresholds, query planning, conversation context, response verification, and general-knowledge routing to improve assistant reliability.
- Developed additional evaluation datasets, designed hint-review procedures, corrected evaluation-grader limitations, and conducted iterative error analysis.
- Conducted local Socratic LoRA training and hyperparameter experiments, including comparisons between base-model responses and fine-tuned hint generation.
- Contributed to page-level hybrid retrieval, comparative pipeline evaluation, and the refinement of the final assistant's behavior.
- Reorganized the repository, preserved experimental configurations and results, and contributed to technical documentation and final system integration.

### Joint Contributions

System architecture, retrieval and chunking experiments, writer model selection, ablation studies, seed training examples, conversation-memory evaluation, experimental analysis, and final system selection.
