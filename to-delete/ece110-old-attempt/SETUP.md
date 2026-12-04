
# Setup Instructions

## 1. Requirements

- Python 3.10 or newer
- Git
- Ollama
- Internet access for initial model downloads

## 2. Clone Repository

git clone <REPOSITORY_URL>
cd ece110-student-helper

## 3. Create Python Environment

python3 -m venv .venv
source .venv/bin/activate

## 4. Install Dependencies

python -m pip install -r requirements.txt

## 5. Install Qwen

Install Ollama from:
https://ollama.com/download/mac

Download the model:

ollama pull qwen3:1.7b

Test it:

ollama run qwen3:1.7b

Type /bye to exit.

## 6. Course Materials

Course documents are organized under:

data/course_materials/student/

The manifest file specifies document metadata,
applicable labs, and access classifications:

data/course_materials/manifest.csv

Only authorized student-accessible materials are
included in the student-facing RAG index.

## 7. Generate RAG Chunks

We support two chunking approaches.

### Option A: Page-Based Chunking

python src/rag/process_pdfs_pages.py

Output:
data/course_materials/chunks_pages.jsonl

### Option B: Section-Based Chunking

python src/rag/process_pdf_sections.py

Output:
data/course_materials/chunks_sections.jsonl

Note: Output filenames must match the actual script settings.

## 8. Run Semantic Retrieval

The retrieval system uses BAAI/bge-small-en-v1.5
to generate embeddings and rank document chunks.

python src/rag/search.py

TODO: Document how to select the page-based
or section-based dataset.

## 9. Run RAG + Qwen

Ensure Ollama is running.

python src/rag/rag_chat.py

The system retrieves relevant course passages
and supplies them to Qwen3-1.7B.

## 10. Evaluation

TODO: Add commands for running retrieval
evaluations and model comparisons.

## 11. Troubleshooting

If Ollama is unavailable, open the Ollama app.

If Python cannot import a library, activate the
virtual environment and reinstall dependencies.

If course materials change, regenerate the chunks
and rebuild their embeddings.
