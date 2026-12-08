# Data

| Folder | Role | Files |
|---|---|---|
| `course_materials/` | The lab manuals and their search index (what the assistant answers from) | PDFs, chunks, embeddings, relevance threshold |
| `train/` | **Training**: what the models learn from | `seed_examples.jsonl` (278 hand-checked examples: the writer LoRA and the answer/abstain gate), `retrieval_questions.jsonl` (50 questions with source annotations: search scoring; they also appear in the seeds), `writer/` (the LoRA data built from the seeds; its `valid.jsonl` is the LoRA's own loss check) |
| `validation/` | **Validation**: used repeatedly while building the system | `tutor_test_questions.jsonl` (42 development questions, "dev42", including edge cases E01–E10), `conversation_tests.jsonl` (11 conversations, 23 turns: memory), `edge_case_questions.jsonl` (the earlier standalone copy of the 10 edge cases; still read by the training-data filter), `lora_sweep_questions.jsonl` (100 for the LoRA sweeps: the 42 dev questions + the 50 general questions + 8 new ones, S01–S08) |
| `test/` | **Test**: run once, on the final system | `handwritten_questions.jsonl` (65; reference answers from the manuals, with the section in each row's `note`) |
| `diagnostic_data/` | Additional question sets used during development | `general_lab_manual_questions.jsonl` (50, "general50"), `fresh_lab_manual_questions.jsonl` (24) |

## How the data was built

1. **Seed examples (278).** Each row has a lab, a question, the expected behavior (answer directly 179, hint only 36,
   say the manual doesn't cover it 26, ask a clarifying question 22, decline as off-topic 15), the reply, and for 223
   rows the IDs of the manual chunks that support it. 26 rows include earlier conversation turns. We wrote 102; Claude
   drafted 176 from the manuals (`origin` field). Every reply and evidence ID was checked by us against the manuals.
2. **Development questions (dev42).** Written for the assistant's behaviors, including 10 edge cases (future labs,
   missing evidence, graded work, instruction overrides, ambiguity, off-topic). The 24 answerable ones are annotated
   with the source PDF, section, page and evidence sentence, which is what lets us score search.
3. **Held-out test (65).** Questions handwritten by us, converted to JSON with AI help. Reference answers were drafted
   by Claude from the cited manual section and checked by us. The set was run once, on the final system
   ([results](../results/8_held_out_test/summary.csv)).
4. **Writer training data.** [`build_sft_data.py`](../src/training/build_sft_data.py) turns seeds into
   instruction-formatted examples: the assistant's prompt and numbered passages, paired with the reply. It adds 58
   "not in the manual" examples built from seeds with their evidence removed, and drops 11 seeds whose wording is too
   close (word overlap ≥ 0.5) to a validation, test or diagnostic question ([stats](train/writer/stats.json)). This
   is a lexical screen: a few test questions still ask about the same facts as training seeds in different words
   (e.g. H039 and V1_047, both about the XBee's serial port).

## Splits

There is no single split ratio: each experiment splits its own data, and every reported number comes from data the
model being measured was not trained on.

| What is trained | Training | Checked on |
|---|---|---|
| LoRA writer | 165 seeds → 214 examples | 29 seeds → 38 examples (about 85 / 15, [split](train/writer/split.json)); then dev42 and the 100 sweep questions |
| Answer/abstain gate | 230 labeled seed questions (5-fold cross-validation) | the dev42 questions with an answer-or-abstain label |
| Final system | — | held-out test, 65 questions |

Earlier Socratic training data is in the [legacy experiment archive](../src/experiments/legacy-lora/sft/).
