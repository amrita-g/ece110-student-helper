"""Turn the ECE110 lab manual PDFs into section-based chunks for search.

Reads:  data/course_materials/student/lab_<N>/*.pdf
Writes: data/course_materials/chunks.jsonl  (one chunk per line)

Each chunk is one section of a manual (e.g. "7.1 Motion Control"), split further
only if it is longer than MAX_WORDS. Run from the project's main folder:

    python src/rag/process_pdfs.py
"""
import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path("data/course_materials")
STUDENT_DIR = ROOT / "student"
OUT_PATH = ROOT / "chunks_sections.jsonl"
MAX_WORDS = 350     # keeps every chunk under the embedding model's 512-token limit
MIN_WORDS = 20      # sections shorter than this (e.g. a bare title page) are dropped

# A numbered section heading, e.g. "3 Background" or "7.2.6 Exercise 1: Transmitting data".
# Characters like ; ( ) { } = are excluded so numbered code lines ("2 Serial.begin(9600);") don't match.
HEADING = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^;(){}=]{2,80})$")
PAGE_NUMBER = re.compile(r"^\d+$")


def clean_page_text(text):
    """Fix the most common PDF extraction problems on one page."""
    text = re.sub(r"\n\s*\n(?=[a-z])", "\n", text)     # blank line in the middle of a sentence
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # word split by a hyphen: "exper-\niments"
    return text


def read_lines(pdf_path):
    """Return every line of the PDF as (page_number, line), skipping the table of contents."""
    reader = PdfReader(pdf_path)
    lines = []
    for page_num, page in enumerate(reader.pages, start=1):
        in_toc = False
        for line in clean_page_text(page.extract_text() or "").split("\n"):
            s = line.strip()
            if s == "Contents":                 # the table of contents runs to the end of this page
                in_toc = True
            if in_toc or PAGE_NUMBER.fullmatch(s):
                continue
            lines.append((page_num, s))
    return lines


def split_into_sections(lines):
    """Cut the document at each heading. Returns a list of (title, start_page, body_lines)."""
    sections, title, start_page, body = [], "Introduction", 1, []
    for page, line in lines:
        if HEADING.match(line) or line == "Note on Prompts":
            sections.append((title, start_page, body))
            title, start_page, body = line, page, []
        else:
            body.append(line)
    sections.append((title, start_page, body))
    return sections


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


def lab_number(folder):
    """'lab_3' -> 3"""
    return int(folder.name.split("_")[1])


def main():
    pdfs = sorted(STUDENT_DIR.glob("lab_*/*.pdf"), key=lambda p: lab_number(p.parent))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {STUDENT_DIR}/lab_*/ - run this from the project's main folder.")

    chunks = []
    for doc_index, pdf_path in enumerate(pdfs):
        lab = lab_number(pdf_path.parent)
        sections = split_into_sections(read_lines(pdf_path))

        for sec_index, (title, page, body) in enumerate(sections):
            # "Note on Prompts" is identical in every manual: keep it only in Lab 0
            if title == "Note on Prompts" and lab != 0:
                continue
            if len(" ".join(body).split()) < MIN_WORDS:
                continue

            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(body)) if p.strip()]
            for piece_index, piece in enumerate(split_long(paragraphs)):
                chunks.append({
                    "chunk_id": f"doc{doc_index:03d}_s{sec_index:02d}_c{piece_index}",
                    "lab_ids": [lab],
                    "source_type": "lab_manual",
                    "source": str(pdf_path.relative_to(ROOT)),
                    "page": page,
                    "section": title,
                    "content": piece,
                })

        print(f"Lab {lab}: {pdf_path.name} -> {sum(c['lab_ids'] == [lab] for c in chunks)} chunks")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\nWrote {len(chunks)} chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()