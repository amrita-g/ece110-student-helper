"""Re-split page-based chunks into section-based chunks."""
import json
import re
import sys
from collections import defaultdict

IN_PATH, OUT_PATH = sys.argv[1], sys.argv[2]
MAX_WORDS = 350

# A numbered section heading: "3 Background", "7.2.6 Exercise 1: Transmitting data..."
# (excludes code lines like "2 Serial.begin(9600);")
HEADING = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^;(){}=]{2,80})$")

chunks = [json.loads(line) for line in open(IN_PATH) if line.strip()]
docs = defaultdict(list)
for c in chunks:
    docs[c["source"]].append(c)


def split_long(paras, max_words):
    """Group paragraphs into pieces of at most max_words."""
    pieces, cur = [], []
    for p in paras:
        if cur and len(" ".join(cur + [p]).split()) > max_words:
            pieces.append(cur)
            cur = []
        cur.append(p)
    if cur:
        pieces.append(cur)
    return pieces


out = []
for source, cs in docs.items():
    cs.sort(key=lambda c: c["chunk_id"])
    first = cs[0]
    doc_prefix = first["chunk_id"].split("_")[0]

    # 1. Rebuild the whole document as (page, line) pairs
    def fix(text):
        text = re.sub(r"\n\n(?=[a-z])", "\n", text)      # blank line inside a sentence
        return re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # word split by a hyphen: "exper-\niments"
    lines = [(c["page"], ln) for c in cs for ln in fix(c["content"]).split("\n")]

    # 2. Cut it into sections at each heading
    sections, title, start_page, body = [], "Introduction", lines[0][0], []
    in_toc, toc_page = False, None
    for page, ln in lines:
        s = ln.strip()
        if s == "Contents":                       # skip the table of contents
            in_toc, toc_page = True, page
            continue
        if in_toc and page == toc_page:
            continue
        in_toc = False
        if re.fullmatch(r"\d+", s):               # page numbers in the footer
            continue
        if HEADING.match(s) or s == "Note on Prompts":
            if any(b.strip() for b in body):
                sections.append((title, start_page, body))
            title, start_page, body = s, page, []
        else:
            body.append(s)
    if any(b.strip() for b in body):
        sections.append((title, start_page, body))

    # 3. "Note on Prompts" is identical in every manual: keep it only in Lab 0
    sections = [sec for sec in sections
                if not (sec[0] == "Note on Prompts" and first["lab_ids"] != [0])]
    # ...and drop near-empty sections (e.g. a title page with only the lab name)
    sections = [sec for sec in sections if len(" ".join(sec[2]).split()) >= 20]

    # 4. Split long sections into pieces of at most MAX_WORDS
    for si, (title, page, body) in enumerate(sections):
        paras = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(body)) if p.strip()]
        for n, piece in enumerate(split_long(paras, MAX_WORDS)):
            out.append({
                "chunk_id": f"{doc_prefix}_s{si:02d}_c{n}",
                "lab_ids": first["lab_ids"],
                "source_type": first["source_type"],
                "source": source,
                "page": page,
                "section": title,
                "content": "\n\n".join(piece),
            })

with open(OUT_PATH, "w") as f:
    for c in out:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"{len(chunks)} page chunks -> {len(out)} section chunks")