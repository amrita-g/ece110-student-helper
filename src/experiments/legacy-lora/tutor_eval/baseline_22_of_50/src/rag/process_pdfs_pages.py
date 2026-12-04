import csv
import json
import re
from pathlib import Path

import pymupdf

ROOT = Path("data/course_materials")
MANIFEST = ROOT / "manifest.csv"
OUTPUT = ROOT / "chunks_pages.jsonl"

MAX_CHARS = 1200
MIN_CHARS = 100


def clean_text(text):
    """Clean PDF formatting without changing the content."""
    text = text.replace("\u00a0", " ")
    text = text.replace("\u00ad", "")
    text = text.replace("\r\n", "\n")

    # Remove spaces at the ends of lines.
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Remove repeated spaces, but preserve line breaks.
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_chunks(text):
    """Split by paragraphs, preserving line structure."""
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:

        # Split unusually long paragraphs at line boundaries.
        if len(paragraph) > MAX_CHARS:
            pieces = paragraph.split("\n")
        else:
            pieces = [paragraph]

        for piece in pieces:
            # If a line itself is too long, retain it whole
            # rather than risk cutting through an equation.
            if len(piece) > MAX_CHARS:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(piece)
                continue

            if len(current) + len(piece) + 2 <= MAX_CHARS:
                current = (
                    current + "\n\n" + piece
                    if current else piece
                )
            else:
                if current:
                    chunks.append(current)
                current = piece

    if current:
        chunks.append(current)

    # Combine very small final chunks with the previous one.
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHARS:
        chunks[-2] += "\n\n" + chunks[-1]
        chunks.pop()

    return chunks


def get_lab_ids(value):
    """Convert '0;1' to [0, 1]."""
    if not value.strip():
        return []

    return [int(x.strip()) for x in value.split(";")]


def process_pdfs():
    records = []
    warnings = []

    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        documents = list(csv.DictReader(f))

    for document in documents:
        filename = document["filename"].strip()
        access = document["access"].strip().lower()
        source_type = document["source_type"].strip()
        lab_ids = get_lab_ids(document["lab_ids"])

        # This chunker reads PDFs only; slides (.pptx) are handled by process_pdfs_sections.py
        if not filename.lower().endswith(".pdf"):
            print(f"SKIPPING non-PDF: {filename}")
            continue

        # Only student-accessible documents are allowed.
        if access != "student":
            print(f"SKIPPING restricted: {filename}")
            continue

        if not lab_ids:
            print(f"SKIPPING missing lab IDs: {filename}")
            continue

        relative = Path(filename)

        # Disallow paths outside the approved student folder.
        pdf_path = (ROOT / relative).resolve()
        student_root = (ROOT / "student").resolve()

        if not pdf_path.is_relative_to(student_root):
            raise ValueError(
                f"Document outside student folder: {filename}"
            )

        if not pdf_path.exists():
            warnings.append(f"Missing file: {filename}")
            continue

        print(f"Processing: {filename}")

        with pymupdf.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf):
                page_num = page_index + 1

                raw_text = page.get_text("text", sort=True)
                cleaned_text = clean_text(raw_text)

                if not cleaned_text:
                    warnings.append(
                        f"No text: {filename}, page {page_num}"
                    )
                    continue

                chunks = split_into_chunks(cleaned_text)

                for chunk_index, content in enumerate(chunks):
                    records.append({
                        "chunk_id": (
                            f"doc{documents.index(document):03d}"
                            f"_p{page_num:03d}"
                            f"_c{chunk_index:03d}"
                        ),
                        "lab_ids": lab_ids,
                        "source_type": source_type,
                        "source": filename,
                        "page": page_num,
                        "content": content
                    })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n-------------------------")
    print(f"Generated {len(records)} chunks")
    print(f"Saved to: {OUTPUT}")

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print("-", warning)


if __name__ == "__main__":
    process_pdfs()