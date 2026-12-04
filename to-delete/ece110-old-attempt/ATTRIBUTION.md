
# Attribution

## 1. Pretrained Models

### BAAI/bge-small-en-v1.5

Source:
https://huggingface.co/BAAI/bge-small-en-v1.5

Purpose:
Generate semantic embeddings for ECE 110 course
documents and student questions.

Usage:
Used as a pretrained embedding model.
No fine-tuning has been performed.

### Qwen3-1.7B

Source:
https://huggingface.co/Qwen/Qwen3-1.7B 

Purpose:
Generate course-grounded tutoring responses.

Usage:
Run locally using Ollama for baseline inference.

Planned:
LoRA-based supervised fine-tuning using a
custom ECE 110 tutoring dataset.

## 2. External Libraries

- PyMuPDF: PDF text extraction
- Sentence Transformers: Embedding generation
- NumPy: Vector similarity calculations
- Requests: Ollama API communication
- PyTorch: ML training and inference
- Hugging Face Transformers: Model loading
- Hugging Face PEFT: LoRA fine-tuning
- Hugging Face TRL: Supervised fine-tuning

Only retain libraries that were actually used.
Training libraries are planned until implemented.

## 3. Dataset Sources

Course documents originate from instructor-authorized
ECE 110 teaching materials.

The dataset includes:
- Lab manuals
- Approved additional course resources
- Generated document chunks

Student submissions and protected grading records
are not included in the student-facing RAG dataset.

## 4. AI-Assisted Development

AI tools used:
- ChatGPT
- DukeGPT (when used)

For each use, record:
- Task
- Generated code or content
- Human modifications
- Debugging and corrections
- Validation performed

Examples to document:
- Initial PDF-processing script
- Manifest-based access filtering
- Section-based chunking improvements
- Semantic retrieval implementation

TODO: Add actual prompts, modifications, and outcomes.

## 5. References

TODO: Add relevant RAG, SFT, LoRA, and Socratic
tutoring papers.

## 6. Licenses

TODO: Verify and record the applicable model,
library, and dataset licenses.
