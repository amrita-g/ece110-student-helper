# Attribution

## Pretrained models

We did not pretrain any model. Each model is used under the license on its model card.

| Model | How we used it | Source |
|---|---|---|
| BGE small English v1.5 | Frozen sentence embeddings for search | [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| BGE reranker base | Cross-encoder that reranks the retrieved passages | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) |
| Qwen3.5-4B, MLX 4-bit | The answer writer and model-based checks (the shipped system) | [mlx-community/Qwen3.5-4B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) |
| Qwen3.5-4B | Base model for our LoRA fine-tuning on the GPU cluster | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Qwen3-1.7B, Qwen3-4B, Gemma 4 E4B (4-bit MLX) | Compared as answer writers | model IDs in [compare_models.py](src/evaluation/compare_models.py) |

Our own trained models: the answer/abstain gate ([models/answerability.joblib](models/answerability.joblib)) and
the LoRA adapters in [models/lora_runs](models/lora_runs).

## Libraries

| Purpose | Libraries |
|---|---|
| PDF text extraction | PyMuPDF and pypdf |
| Search | Sentence Transformers (embeddings, reranker), rank-bm25 (keyword search), NumPy |
| Answer/abstain gate and metrics | scikit-learn, joblib |
| Running the model on a Mac | Apple MLX, MLX-LM |
| LoRA training on the GPU cluster | PyTorch, Hugging Face Transformers, PEFT, Accelerate, safetensors |
| Model downloads | Hugging Face Hub |
| Charts | Matplotlib |

Exact versions: [requirements.txt](requirements.txt) (Mac) and
[src/training/cluster/requirements.txt](src/training/cluster/requirements.txt) (cluster).

## Data

| Data | Origin |
|---|---|
| Lab 0–3 manuals and the Lab 3 slides | Duke ECE 110 course materials, listed in [manifest.csv](data/course_materials/manifest.csv). They remain the property of their authors and are used only for this course project. |
| Training seed examples ([data/train](data/train)) | Curated and checked by us against the manuals; the LoRA training data is built from them by [build_sft_data.py](src/training/build_sft_data.py), which also adds synthetic "not covered" examples ([stats](data/train/writer/stats.json)) |
| Validation questions and conversations ([data/validation](data/validation)) | Curated by us |
| Held-out test questions ([data/test](data/test)) | Handwritten by us; converted to JSON with AI help (below). Reference answers drafted by Claude from the lab manuals (section noted per question) and checked by us |
| Diagnostic question sets ([data/diagnostic_data](data/diagnostic_data)) | Drafted with ChatGPT, then checked by us against the manuals |

## AI assistance

We used two AI coding assistants: **ChatGPT** and **Claude**. Both wrote code and text that we reviewed, ran and changed. We made the design decisions, ran every experiment and training job, checked replies against the lab manuals, and chose the final system from the saved
results. All reported numbers come from the saved result files linked in the README.

| Area | What the AI assistant did | What we did |
|---|---|---|
| Answer/abstain gate, clarification and evidence checks ([assistant.py](src/rag/assistant.py), [evidence_checks.py](src/rag/evidence_checks.py)) | ChatGPT helped edit the gate and clarification routing, add the manual-evidence check, and diagnose wrong refusals | Compared runs before and after each change and read the individual replies |
| Evaluation questions and grading | ChatGPT drafted the extra question sets and a blind hint-review procedure, and helped revise grading checks that were sensitive to wording | Checked the questions against the manuals and for overlap with training data; compared runs under the same grader |
| Local (Mac) Socratic LoRA experiments ([legacy-lora](src/experiments/legacy-lora)) | ChatGPT helped write the Mac sweep and debug Metal memory errors | Ran the sweep and reviewed the validation results |
| GPU-cluster LoRA training ([train_lora_cluster.py](src/training/train_lora_cluster.py), [import_cluster_runs.py](src/training/import_cluster_runs.py), [run_sft.py](src/training/run_sft.py), [build_sft_data.py](src/training/build_sft_data.py), [chat_format.py](src/rag/chat_format.py)) | Claude helped find the cause of the first sweep's failure (training and inference used different chat templates), wrote the shared prompt format, the token-level training data, the cluster training script with generated-answer checks, the import checks, and the safeguard that keeps an adapter worse than the base model out of the assistant | Ran the training on the cluster, read the logs and sample answers, chose the settings (16/24/32 layers, then ranks 4–64) and decided to keep the base model |
| LoRA rank and scale sweeps ([lora_sweeps.py](src/training/lora_sweeps.py)) | Claude found that the base model and the adapter had been given different prompts and reply limits, unified them, wrote the sweep script with the scale-0 check, and drafted the 8 new questions of the 100-question sweep set | Took up the suggestion to sweep rank and scale, chose to retrain so the adapter was the only difference, ran the training and the sweeps, and read the results |
| Data split and test set | Claude converted our handwritten test questions to JSON and helped plan the train / validation / test split | Wrote the questions and chose the split |
| Repository and documentation | ChatGPT and Claude helped reorganize the folders and draft the README, SETUP, this file and the results/data/models READMEs | Reviewed and edited the text and checked every number against the saved results |
| Presentation slides and speaker notes | We consulted ChatGPT for feedback on which results to present, how to organize the slides, and how to explain the methods and charts. It suggested wording and helped check claims against the saved results. | We selected the examples and figures, prepared the slides, reviewed and adapted the suggested wording, and recorded the walkthrough. |

## References

- Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), 2021.
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), 2020.
