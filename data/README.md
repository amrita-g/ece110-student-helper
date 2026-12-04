# Data

| Folder | Role | Files |
|---|---|---|
| `course_materials/` | The lab manuals and their search index (what the assistant answers from) | PDFs, chunks, embeddings, relevance threshold |
| `train/` | **Training** (~70%): what the models learn from | `seed_examples.jsonl` (278 hand-checked examples: the writer LoRA and the answer/abstain gate), `retrieval_questions.jsonl` (50 questions: gate training and search scoring), `writer/` (the LoRA data built from the seeds; its `valid.jsonl` is the LoRA's own loss check) |
| `validation/` | **Validation** (~15%): used repeatedly while building the system | `tutor_test_questions.jsonl` (42 dev questions, stage B), `conversation_tests.jsonl` (11 conversations, memory), `edge_case_questions.jsonl` (10) |
| `test/` | **Test** (~15%): human-written, never used to make decisions; run once on the final system | `handwritten_questions.jsonl` (65; reference answers still to fill in) |
| `extra_testing_material/` | AI-written question sets, also used during development; extra checks, not the official test | `general_lab_manual_questions.jsonl` (50), `fresh_lab_manual_questions.jsonl` (24) |
| `legacy_socratic/` | Training data of the earlier Socratic-tutor LoRA; not used by the current assistant | `socratic_labs_0_3/`, `socratic_v2/` |
| `to_delete/` | Exact duplicates, safe to delete | `socratic_old/` (all 3 files are contained in `legacy_socratic/socratic_labs_0_3/train.jsonl`), `check_test_set.py` (identical copy in `to-delete/ece110-old-attempt/`; it checked the old Socratic data) |

`build_sft_data.py` drops any seed that is a near-copy of a question in `validation/`, `test/` or
`extra_testing_material/`, so the evaluations stay fair.
