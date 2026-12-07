# Data

| Folder | Role | Files |
|---|---|---|
| `course_materials/` | The lab manuals and their search index (what the assistant answers from) | PDFs, chunks, embeddings, relevance threshold |
| `train/` | **Training** (~70%): what the models learn from | `seed_examples.jsonl` (278 hand-checked examples: the writer LoRA and the answer/abstain gate), `retrieval_questions.jsonl` (50 questions: gate training and search scoring), `writer/` (the LoRA data built from the seeds; its `valid.jsonl` is the LoRA's own loss check) |
| `validation/` | **Validation** (~15%): used repeatedly while building the system | `tutor_test_questions.jsonl` (42 dev questions, stage B), `conversation_tests.jsonl` (11 conversations, memory), `edge_case_questions.jsonl` (10), `lora_sweep_questions.jsonl` (100 for the LoRA sweeps: the 42 dev questions + the 50 general questions + 8 new ones, S01–S08) |
| `test/` | **Test** (~15%): human-written, never used to make decisions; run once on the final system | `handwritten_questions.jsonl` (65; reference answers taken from the manuals, with the section in each row's `note`) |
| `diagnostic_data/` | Additional question sets used during development | `general_lab_manual_questions.jsonl` (50), `fresh_lab_manual_questions.jsonl` (24) |

`src/training/build_sft_data.py` uses question text from `validation/`, `test/`, and `diagnostic_data/` to filter near-duplicate training seeds. See the [held-out results](../results/8_held_out_test/summary.csv) for the final evaluation. Earlier Socratic training data is in the [legacy experiment archive](../src/experiments/legacy-lora/sft/).
