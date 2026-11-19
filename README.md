
# ECE 110 AI Student Helper

A course-specific AI teaching assistant for Duke University's
ECE 110 laboratory course. The system uses retrieval-augmented
generation (RAG) and a language model to help students learn
through explanations, guided questions, and progressive hints.

## What it Does

The ECE 110 AI Student Helper retrieves relevant information
from approved course materials and uses it to generate grounded,
Socratic responses to student questions. Students select their
current lab, and retrieval is restricted to material available
through that lab. The system is designed to guide students
without revealing completed graded solutions.

## Quick Start

See [SETUP.md](SETUP.md) for installation instructions.

The current pipeline consists of:

1. PDF extraction and preprocessing
2. Page-based or section-based text chunking
3. BGE-small-en-v1.5 embeddings
4. Semantic similarity retrieval
5. Qwen3-1.7B for grounded response generation

Course content is indexed separately from language-model
fine-tuning, so documents can be updated without retraining Qwen.

## Video Links

- Demo video: TODO
- Technical walkthrough: TODO

## Evaluation

### RAG Chunking Comparison

We are evaluating two chunking strategies:

- Page-based chunking: `process_pdfs_pages.py`
- Section-based chunking: `process_pdf_sections.py`

Both strategies produce separate JSONL datasets.

We will compare their retrieval performance using the same
embedding model and evaluation questions.

Planned metrics:
- Recall@3
- Recall@5
- Source/page correctness
- Retrieval latency

Results: TODO

### Language Model Evaluation

Planned comparisons:
- Base Qwen without RAG
- Base Qwen with RAG
- Fine-tuned Qwen with RAG

Planned metrics:
- Answer-leak rate
- Hint quality
- Groundedness
- Hint-level adherence

Results: TODO

## Individual Contributions

### Team Member 1
TODO: Describe contributions.

### Team Member 2
TODO: Describe contributions.
