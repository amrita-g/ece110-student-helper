# Results: how the assistant was built, step by step

Folders are numbered in the order the decisions were made. Each one answers one question. The question sets are
described in [data/README.md](../data/README.md): **dev42** is validation (`data/validation/tutor_test_questions.jsonl`),
**general50** and **fresh24** are the AI-written extra testing material, and the handwritten **test** set was run once,
on the final system (section 8).

Summary charts (`1_model_selection/model_selection.png`, `2_retrieval/retrieval.png`, `3_answer_gate/answer_gate.png`,
`4_assistant_iterations/iterations.png`, `8_held_out_test/failures.png`, `final_results.png`) are drawn from the saved
CSV files by `.venv/bin/python -B -m src.evaluation.results_charts`.

"Pass rate" = share of questions where the reply did what the question needed: answer correctly, give a hint
(graded work), say the manual doesn't cover it, decline off-topic, or ask to clarify.

## 1. Which language model? — `1_model_selection/`

Same assistant, same 42 dev questions, different writer models (all 4-bit on a 16 GB Mac).

| Model | Pass rate | Folder |
|---|---|---|
| Qwen3-1.7B, first run | 0.381 | `qwen3-1.7b_first_run/` |
| Qwen3-1.7B | 0.405 | `qwen3-1.7b/` |
| Gemma 4 E4B | 0.476 | `comparison/gemma4-e4b/` |
| Qwen3-4B | 0.548 | `qwen3-4b/` |
| **Qwen3.5-4B** (chosen) | 0.619–0.643 | `comparison/qwen3.5-4b/`, `qwen3.5-4b/` |

`comparison/summary.csv` has all of them side by side. `qwen3-1.7b/` and `qwen3-4b/` also hold the **ablations**
(what each part of the system adds) and a **prompt comparison**:

| Configuration (Qwen3-4B) | Pass rate |
|---|---|
| no_rag (model alone, no manual) | 0.095 |
| rag_only (search + model, no gate or guardrails) | 0.357 |
| assistant without the answer/abstain gate | 0.405 |
| assistant with the old score-threshold gate | 0.476 |
| **assistant** (trained gate) | 0.548 |
| assistant, strict prompt | 0.619 |

## 2. How to search the manual? — `2_retrieval/`

| File | Shows |
|---|---|
| `retrieval_summary.csv` | 50 questions: dense vs BM25 vs hybrid search, section vs page chunks (sections + hybrid: Hit@1 0.72) |
| `retrieval_summary_general_lab_manual_questions.csv` | adding the reranker: Hit@1 0.83 → **0.97**, at ~0.9 s per search |
| `retrieval_seeds_summary.csv`, `retrieval_seeds_misses.csv` | the same check on 223 training-seed questions, per lab, with the misses |
| `chunking_coverage.csv` | whether each answer's evidence lands inside one chunk |

## 3. When to say "the manual doesn't cover it"? — `3_answer_gate/`

| Iteration | Held-out balanced accuracy | File |
|---|---|---|
| Score threshold (0.53), first version | 0.65 | `threshold_tuning.csv`, `threshold_scores.csv` |
| Re-tuned threshold | 0.82 (but refuses 36% of answerable questions) | `answerability_check/summary.csv` |
| **Logistic regression on search features** (shipped) | 0.85, AUC 0.94, refuses 19% | `answerability_check/summary.csv` |

`answerability_check/ablation.csv`: which features matter (dense 0.75 → + BM25 0.81 → + coverage 0.86).
`answerability_training.json`: the shipped gate's training record.

## 4. Fixing the assistant, round by round — `4_assistant_iterations/`

| Round | dev42 (validation) | general50 | fresh24 |
|---|---|---|---|
| 1. Qwen3.5-4B + asks to clarify vague questions | **0.786** `dev42/1_qwen3.5_clarification/` | 0.66 `general50/1_first_run/` | 0.833 `fresh24/1_baseline/` |
| 2. Grader fixed (same replies, regraded) | | 0.74 `general50/2_regraded/` | |
| 3. Fixes from the general-set failures | 0.762 `dev42/2_fixes/` | **0.94** `general50/3_fixes/` | |
| 4. Final base system (format frozen) | **0.786** `dev42/3_final_base/` | **0.94** `general50/4_final_base_and_lora/` | |

Tried and rejected (fresh24): two graded-work hint variants both lowered the pass rate, 0.833 → 0.792
(`fresh24/2_hints/`) → 0.708 (`fresh24/3_grounded_hints/`), so the baseline hint behavior was kept.

`general50/4_final_base_and_lora/run_log.txt` is the terminal output of that final base-vs-LoRA run.

`1_qwen3.5_clarification/regraded/` holds two regrades of round 1 (`original`, `evidence_gate`).

The round labels follow the folder names and scores; check them against your commit history before quoting them
in the report.

## 5. Does it remember the conversation? — `5_conversation_memory/`

11 conversations, 23 turns: 78% of turns pass both the answer and the memory check (`summary.csv`);
`pass_by_role.png` breaks it down by kind of turn (follow-up, clarification answer, new topic, off-topic, graded work).

## 6. Does fine-tuning the writer (LoRA) help? — `6_lora_writer/`

| Iteration | What happened | dev42 pass rate |
|---|---|---|
| Base model (no adapter) | `base_dev_eval/` | **0.786** |
| 1. 7-setting sweep on a GPU (`gpu_*`: learning rate, rank, layers, Adam vs AdamW) | best validation loss 0.797, but the adapters started every reply with "Thinking Process…": training and answering used different prompts | 0.286 |
| 2. Prompt fixed; layer sweep 16 / 24 / 32 (`gpu2_*`) | 16 layers abstained on almost everything; 24 and 32 worked; answers shorter and more cautious | 0.524 (24) / **0.595** (32) |
| Held-out check (general50) | `../4_assistant_iterations/general50/4_final_base_and_lora/` | base 0.94, LoRA 0.92 |
| 3. Same prompt and reply limit as the base model; rank 4 / 8 / 16 / 32 / 64 (`gpu3_*`) | Training logs and cluster answer checks for the adapters evaluated in section 7. Rank 64 failed the answer check (mostly replied NOT_IN_MANUAL) | see section 7 |

Conclusion: with about 200 training examples, LoRA made answers shorter and more cautious but less complete; the
base model + trained gate stays the shipped system. `summary.csv` (every run), `curves.png` (validation curves),
`stage_b.png` (dev results vs base, rounds 1–2), `<run>/curve.png` and `<run>/answers.jsonl` (sample answers
before/after).

## 7. Which LoRA rank and strength? — `7_lora_sweeps/`

Made by `src/training/lora_sweeps.py` on the 100-question sweep set (`data/validation/lora_sweep_questions.jsonl`),
with new adapters trained after base and LoRA were given the same prompt and reply limit, so **the adapter is the
only difference** (rounds 1 and 2 above gave the LoRA an extra "reply NOT_IN_MANUAL" sentence and a 300-token
limit). **Rank sweep:** ranks 4, 8, 16, 32 and 64 (all 32 layers, scale 20). **Scale sweep:** the rank-8 adapter at
scale 0, 2.5, 5, 10, 15 and 20. Scale 0 must reproduce the base model reply for reply (`scale0_check.txt`).
`summary.csv` and `sweeps.png` collect everything; each run's replies are in `base/`, `rank/rank_<r>/` and
`scale/scale_<s>/` (rank 8 is `scale/scale_20/`).

| Setting | Pass (100) | Correct answers (58) | "Not covered" right (17) | Val loss |
|---|---|---|---|---|
| Base model | **0.87** | **51** | 16 | |
| Rank 4 | 0.80 | 43 | 17 | 0.738 |
| Rank 8 | 0.82 | 45 | 17 | **0.704** |
| Rank 16 | 0.78 | 41 | 17 | 0.746 |
| Rank 32 | 0.75 | 38 | 17 | 0.767 |
| Rank 64 | 0.48 | 12 | 17 | 0.941 |
| Rank 8, scale 0 | 0.87 | 51 | 16 | |
| Rank 8, scale 2.5 | 0.82 | 48 | 14 | |
| Rank 8, scale 5 | 0.84 | 48 | 16 | |
| Rank 8, scale 10 | 0.85 | 49 | 16 | |
| Rank 8, scale 15 | 0.83 | 46 | 17 | |
| Rank 8, scale 20 | 0.82 | 45 | 17 | |

- **Check passed:** scale 0 gave 100/100 replies identical to the base model, so the adapter is the only difference.
- **No setting beat the base model.** Lower validation loss did not mean better answers: rank 8 had the lowest
  loss but still lost 7 questions to the base model and gained 2.
- **Rank:** more rank, worse answers; rank 64 deferred to the TA on 60% of questions.
- **Scale:** turning the rank-8 adapter down moves it back toward the base model (scale 10: 3 lost, 1 gained)
  without passing it. A difference of 1–3 questions is within run-to-run noise (one run per setting, sampling
  temperature 0.3).
- **What the adapter changes:** 43 questions get the same reply in every run (hints, clarifications, off-topic
  declines and gate refusals never reach the writer). On the rest, adapters answer more cautiously: they catch
  every "not covered" question but defer or leave out details on answerable ones. A few "lost" answers may be
  grader misses (e.g. T024 at scale 10 lists the resistor values but was graded as missing them).

Round 3's cluster charts: `../6_lora_writer/round3_rank_curves.png` (validation loss per rank) and
`../6_lora_writer/round3_answer_checks.png` (the cluster's 12-example answer checks).

## 8. The held-out test — `8_held_out_test/`

The 65 handwritten questions, run once on the final system (base Qwen3.5-4B + reranker + trained gate). The automatic
grader passed 46/65; reading the replies, we marked 7 more as correct (`human_pass` in `assistant.csv`), so
**53/65 (81.5%)** pass. `summary.png` breaks it down by expected behavior, `failures.png` sorts the 12 failures: 8
refusals of questions the manual covers (mostly short ones like "What is IDC?"), 3 answers missing key facts, and 1
answer where it should have asked to clarify.

## Removed: now in `_to_delete/to_delete_results/`

Nothing here is used. Safe to delete before submitting (keeps the repository clean).

| Folder | Why |
|---|---|
| `old_pipeline/` | Results of the earlier "tutor" pipeline (`tutor_eval`, `router_check*`, `verifier_check*`, `block7_*`, `guardrails*`, Socratic LoRA `training`, ...). Its code is no longer in `src/`. All but `router_check*` and `guardrails*` have identical copies in `src/experiments/legacy-lora/`. |
| `duplicates/` | `dev42_round2` = `dev42/3_final_base`, `general_set_round2` = `general50/4_final_base_and_lora` (identical replies and grades), and a timestamped copy of `dev42/1_qwen3.5_clarification`. |
| `lora_writer_cluster3_raw/` | The round-3 cluster output as downloaded: every file is identical to `6_lora_writer/gpu3_*` (copied there by the import); its two summary charts were kept as `6_lora_writer/round3_*.png` |
| `scratch/` | Smoke tests (`lora_writer_quick`, a 3-question targeted run, a quick test) and a runtime log. |
