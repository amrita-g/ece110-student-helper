"""Turn the ECE 110 course documents into section-based chunks for search.

Reads:  data/course_materials/manifest.csv   (which documents to use, their labs, who may see them)
        the PDFs (lab manuals) and PPTX files (lab slides) it lists
Writes: data/course_materials/chunks_sections.jsonl  (one chunk per line)

Lab manuals are split at their numbered section headings (e.g. "7.1 Motion Control");
slides become one chunk per slide. Any section longer than MAX_WORDS is split further.
Only documents with access = student are used.

Run from the project's main folder:
    python src/rag/process_pdfs_sections.py
"""
import csv
import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path("data/course_materials")
MANIFEST = ROOT / "manifest.csv"
STUDENT_DIR = ROOT / "student"
OUT_PATH = ROOT / "chunks_sections.jsonl"
MAX_WORDS = 350     # keeps every chunk under the embedding model's 512-token limit
MIN_WORDS = 20      # sections shorter than this (e.g. a bare title page) are dropped

# A numbered section heading, e.g. "3 Background", "7.2.6 Exercise 1: Transmitting data"
# or "6.5 3-Pin PING))) Sensor and Serial Monitor".
#  - the first number is at most two digits, so a value like "200 G, or" is not a heading
#  - '(' ';' '{' '}' '=' are not allowed, so numbered code lines ("2 Serial.begin(9600);") don't match
HEADING = re.compile(r"^(\d{1,2}(?:\.\d+)*)\s+([A-Z0-9][^;({}=]{2,80})$")
PAGE_NUMBER = re.compile(r"^\d+$")
HEADING_TITLES = {"Note on Prompts", "Reminder on Prompts"}   # unnumbered headings to split at


def is_heading(line):
    if line in HEADING_TITLES:
        return True
    # A heading never ends like a sentence or a list item: "1 MV." or "200 G, or" are body text
    return bool(HEADING.match(line)) and not re.search(r"[.,:;]$|\b(or|and)$", line)


def clean_page_text(text):
    """Fix the most common PDF extraction problems on one page."""
    text = re.sub(r"\n\s*\n(?=[a-z])", "\n", text)     # blank line in the middle of a sentence
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # word split by a hyphen: "exper-\niments"
    return text


# ---------- reading documents ----------

def read_pdf_lines(path):
    """Every line of a PDF as (page_number, line), skipping the table of contents."""
    lines = []
    for page_num, page in enumerate(PdfReader(path).pages, start=1):
        in_toc = False
        for line in clean_page_text(page.extract_text() or "").split("\n"):
            s = line.strip()
            if s == "Contents":                 # the table of contents runs to the end of this page
                in_toc = True
            if in_toc or PAGE_NUMBER.fullmatch(s):
                continue
            lines.append((page_num, s))
    return lines


def pdf_sections(path):
    """Cut a PDF at each heading. Returns a list of (title, start_page, body_lines)."""
    sections, title, start_page, body = [], "Introduction", 1, []
    for page, line in read_pdf_lines(path):
        if is_heading(line):
            sections.append((title, start_page, body))
            title, start_page, body = line, page, []
        else:
            body.append(line)
    sections.append((title, start_page, body))
    return sections


def pptx_sections(path):
    """One section per slide: (slide title, slide number, text lines). Needs python-pptx."""
    from pptx import Presentation
    sections = []
    for number, slide in enumerate(Presentation(path).slides, start=1):
        texts = [shape.text_frame.text.strip() for shape in slide.shapes
                 if shape.has_text_frame and shape.text_frame.text.strip()]
        if not texts:
            continue
        title_shape = slide.shapes.title
        title = title_shape.text_frame.text.strip() if title_shape is not None and title_shape.has_text_frame else texts[0]
        body = [t for t in texts if t != title]
        sections.append((f"Slide {number}: {title.splitlines()[0]}", number, "\n".join(body).splitlines()))
    return sections


# ---------- splitting long sections ----------

def split_long(paragraphs, max_words=MAX_WORDS):
    """Group paragraphs into pieces of at most max_words.
    A single paragraph that is itself too long is broken up line by line."""
    units = []  # (text, separator that follows it)
    for p in paragraphs:
        if len(p.split()) > max_words:
            units += [(line, "\n") for line in p.split("\n")]
            units[-1] = (units[-1][0], "\n\n")
        else:
            units.append((p, "\n\n"))

    pieces, current, count = [], [], 0
    for text, sep in units:
        n = len(text.split())
        if current and count + n > max_words:
            pieces.append(current)
            current, count = [], 0
        current.append((text, sep))
        count += n
    if current:
        pieces.append(current)
    # a tiny leftover piece reads better attached to the piece before it
    if len(pieces) > 1 and sum(len(t.split()) for t, _ in pieces[-1]) < MIN_WORDS:
        last = pieces.pop()
        pieces[-1] += last
    return ["".join(t + s for t, s in piece).strip() for piece in pieces]


# ---------- manifest ----------

def read_manifest():
    """Documents to process: only access = student, only files inside the student folder."""
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    student_root = STUDENT_DIR.resolve()
    documents = []
    for row in rows:
        filename = row["filename"].strip()
        if row["access"].strip().lower() != "student":
            print(f"SKIPPING restricted: {filename}")
            continue
        lab_ids = [int(x) for x in row["lab_ids"].split(";") if x.strip()]
        if not lab_ids:
            print(f"SKIPPING missing lab IDs: {filename}")
            continue
        path = (ROOT / filename).resolve()
        if not path.is_relative_to(student_root):
            raise ValueError(f"Document outside the student folder: {filename}")
        if not path.exists():
            print(f"WARNING missing file: {filename}")
            continue
        documents.append({"filename": filename, "path": path, "lab_ids": lab_ids,
                          "source_type": row["source_type"].strip()})
    return documents


def main():
    documents = read_manifest()
    if not documents:
        raise SystemExit(f"No documents found via {MANIFEST} - run this from the project's main folder.")

    chunks = []
    for doc_index, doc in enumerate(documents):
        suffix = doc["path"].suffix.lower()
        if suffix == ".pdf":
            sections = pdf_sections(doc["path"])
        elif suffix == ".pptx":
            sections = pptx_sections(doc["path"])
        else:
            print(f"SKIPPING unsupported file type: {doc['filename']}")
            continue

        before = len(chunks)
        for sec_index, (title, page, body) in enumerate(sections):
            # "Note on Prompts" is the same in every manual: keep it only once (Lab 0)
            if title in HEADING_TITLES and 0 not in doc["lab_ids"]:
                continue
            if len(" ".join(body).split()) < MIN_WORDS:
                continue
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(body)) if p.strip()]
            for piece_index, piece in enumerate(split_long(paragraphs)):
                chunks.append({
                    "chunk_id": f"doc{doc_index:03d}_s{sec_index:02d}_c{piece_index}",
                    "lab_ids": doc["lab_ids"],
                    "source_type": doc["source_type"],
                    "source": doc["filename"],
                    "page": page,
                    "section": title,
                    "content": piece,
                })

        print(f"\nLab {doc['lab_ids']}: {doc['filename']} -> {len(chunks) - before} chunks")
        for c in chunks[before:]:
            print(f"   p{c['page']:<3} {len(c['content'].split()):4}w  {c['section'][:70]}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(chunks)} chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()