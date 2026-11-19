import sys
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 0. Choose which chunk file to search
#    python src/rag/search.py            -> section chunks (default)
#    python src/rag/search.py pages      -> page chunks (for comparison)
CHUNK_FILES = {
    "sections": "data/course_materials/chunks_sections.jsonl",
    "pages": "data/course_materials/chunks_pages.jsonl",
}
version = sys.argv[1] if len(sys.argv) > 1 else "sections"
CHUNKS_FILE = CHUNK_FILES[version]

# bge models work best when the question (not the chunks) starts with this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# 1. Load our RAG dataset
with open(CHUNKS_FILE) as f:
    chunks = [json.loads(line) for line in f]

print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

# 2. Load the embedding model
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 3. Convert all chunks into numerical vectors
#    The section title is included because it carries a lot of meaning.
#    .get() keeps this working for page chunks, which have no "section" field.
texts = [f"{chunk.get('section', '')}\n{chunk['content']}" for chunk in chunks]

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True
)

print("Embeddings generated successfully!")


# 4. Search for relevant chunks
def search(question, current_lab, top_k=3):

    # Embed the student's question
    question_vector = model.encode(
        [QUERY_PREFIX + question],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0]

    # Compare question with every chunk
    scores = embeddings @ question_vector

    # Only include current and earlier labs
    allowed_indices = [
        i for i, chunk in enumerate(chunks)
        if any(
            lab <= current_lab
            for lab in chunk["lab_ids"]
        )
    ]

    # Rank allowed chunks by similarity
    ranked = sorted(
        allowed_indices,
        key=lambda i: scores[i],
        reverse=True
    )

    return [
        (chunks[i], scores[i])
        for i in ranked[:top_k]
    ]


# 5. Interactive testing
if __name__ == "__main__":
    while True:
        question = input("\nAsk a question (or type quit): ")

        if question.lower() == "quit":
            break

        lab = int(input("Current lab (0 or 1): "))

        results = search(question, lab)

        for chunk, score in results:
            print("\n" + "=" * 50)
            print("SOURCE:", chunk["source"])
            print("PAGE:", chunk["page"])
            print("SECTION:", chunk.get("section", "-"))
            print("SIMILARITY:", round(float(score), 3))
            print("TEXT:")
            print(chunk["content"][:1000])