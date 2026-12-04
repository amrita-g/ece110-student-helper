# Attribution

## Models

| Model | How it was used | Source |
|---|---|---|
| BGE small English v1.5 | Frozen sentence embeddings for retrieval | [Model card](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| BGE reranker base | Cross-encoder reranking of retrieved lab passages | [Model card](https://huggingface.co/BAAI/bge-reranker-base) |
| Qwen3.5-4B, MLX 4-bit | Local response generation and model-based checks | [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) |
| Qwen3.5-4B | Pretrained model adapted with LoRA in the GPU-cluster experiments | [Base checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Qwen3-1.7B, Qwen3-4B, and Gemma 4 E4B | Earlier model comparisons | [Model comparison and model IDs](src/evaluation/compare_models.py) |

See each model card for its license and usage terms. The team did not pretrain these models.

## Libraries

- **Retrieval and preprocessing:** PyMuPDF extracts PDF text. Sentence Transformers supplies the embedding and reranking interfaces. NumPy supports similarity and ranking calculations. `rank-bm25` provides lexical scoring.
- **Answerability and evaluation:** scikit-learn supplies the answerability classifiers and metrics. Joblib persists the fitted gate. Matplotlib generates the evaluation and training plots.
- **Local inference and training:** Apple MLX and MLX-LM load the quantized model and adapters and run generation. Hugging Face Hub supplies pretrained checkpoints.
- **Cluster training:** PyTorch runs CUDA training. Hugging Face Transformers handles the model and tokenizer. PEFT inserts and saves the LoRA adapters.

See [local dependencies](requirements.txt) and [cluster dependencies](src/training/cluster/requirements.txt) for the environment definitions.

## Materials and datasets

- The course materials are Duke ECE 110 Lab 0–3 handouts and a Lab 3 slide deck. The [source manifest](data/course_materials/manifest.csv) lists the files and their lab scope. The course materials retain their original ownership.
- The team curated the [training seed examples](data/train/seed_examples.jsonl) and the evaluation questions in [data/validation](data/validation), [data/test](data/test) and [data/extra_testing_material](data/extra_testing_material). The [writer data builder](src/training/build_sft_data.py) assembles the training inputs and separates training and validation. The [writer data statistics](data/train/writer/stats.json) document filtering and synthetic hard negatives.

## AI-assisted development

We used ChatGPT in Codex for implementation assistance, test-case drafting, debugging, experiment analysis, and editing the project documentation. The team chose the final system design, reviewed assistant replies against lab materials, and made the model-selection decision using the saved evaluations.

| Area | AI-assisted work | What the team checked or changed |
|---|---|---|
| RAG and answerability | Helped edit the gate and clarification routing, add a manual-evidence check, and diagnose incorrect refusals. Relevant code is in [assistant.py](src/rag/assistant.py). | Compared before-and-after runs and inspected individual replies for incorrect refusals or guesses. |
| Evaluation | Drafted fresh lab questions and a blind hint-review procedure. Helped revise grading checks after identifying wording-sensitive scores. | Checked question overlap, reviewed examples against the manuals, and compared runs under the same grader. |
| Local LoRA experiments | Helped write the Mac sweep and debug Metal memory failures. Proposed training the final-layer adapters with reply-only loss and a frozen prefix. | Amrita ran the jobs and checked validation results. The cluster runs were executed by the project partner. The [cluster logs and results](results/6_lora_writer) document the final comparison. |
| Repository and documentation | Helped reorganize the repository, draft setup instructions, and summarize saved evaluation outputs. | The reported scores are taken from the saved CSVs linked in the README. |

The [LoRA paper](https://arxiv.org/abs/2106.09685) and the [retrieval-augmented generation paper](https://arxiv.org/abs/2005.11401) describe the underlying techniques used in the project.
