"""Search the ECE110 course chunks with three methods:

    dense   - embeddings (BGE): finds chunks with the same MEANING
    bm25    - keyword search:    finds chunks with the same exact WORDS (pin numbers, Serial2, 1500µs)
    hybrid  - both, merged with Reciprocal Rank Fusion (RRF)

Saved files:
    data/course_materials/embeddings_<version>.npy   chunk embeddings, reused on later runs
    results/search_log.jsonl                          every search you run, with its top results

Run from the project's main folder:
    python src/rag/search.py                              # section chunks, hybrid search
    python src/rag/search.py --mode dense                 # embeddings only
    python src/rag/search.py --mode bm25                  # keywords only
    python src/rag/search.py --mode all                   # show all three side by side
    python src/rag/search.py --chunks pages               # use the page chunks instead

Use from other code:
    from search import Searcher
    searcher = Searcher("sections")
    results = searcher.search("how do I stop the servo", current_lab=1, mode="hybrid")
"""
import os
import re
import json
import argparse
from datetime import datetime

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNK_FILES = {
    "sections": "data/course_materials/chunks_sections.jsonl",
    "pages": "data/course_materials/chunks_pages.jsonl",
}
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge models work best when the question (not the chunks) starts with this prefix
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LOG_FILE = "results/search_log.jsonl"
RRF_K = 60        # standard constant for Reciprocal Rank Fusion
MODES = ["dense", "bm25", "hybrid", "rerank"]

# rerank: hybrid search picks RERANK_CANDIDATES chunks, then a cross-encoder reads the question and each
# chunk TOGETHER and re-orders them. Slower than the embeddings (which compare two separate vectors), so it
# only sees the shortlist. Downloaded once (about 1.1 GB): see the run instructions in the README.
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 20

# Abbreviations students type that the manual spells out (or the other way round). The full words are
# added to the search query, so "what does tx mean" also finds "transmit". Whole words only.
ABBREVIATIONS = {
    "tx": "transmit", "rx": "receive", "pot": "potentiometer", "pots": "potentiometers", "gnd": "ground",
    "pwm": "pulse width modulation", "cw": "clockwise", "ccw": "counterclockwise", "dmm": "multimeter",
    "kvl": "Kirchhoff's voltage law", "kcl": "Kirchhoff's current law", "vcc": "5V power",
    "ir": "infrared", "mega": "ATMEGA 2560",
}
ABBREVIATION = re.compile(r"\b(" + "|".join(ABBREVIATIONS) + r")\b", re.IGNORECASE)


def expand_abbreviations(question):
    """'what do tx and rx mean' -> 'what do tx and rx mean (transmit receive)'."""
    extra = list(dict.fromkeys(ABBREVIATIONS[m.lower()] for m in ABBREVIATION.findall(question)))
    return f"{question} ({' '.join(extra)})" if extra else question


def tokenize(text):
    """Split text into lowercase words for BM25.
    - units are spelled out so they match what students type: 'µs' -> 'us', 'Ω' -> 'ohm'
    - numbers are split from letters: '1500µs' -> '1500', 'us';  'Serial2' -> 'serial', '2'
    - decimals stay together: '1.5'"""
    text = text.lower().replace("µ", "u").replace("μ", "u").replace("ω", " ohm ")
    return re.findall(r"\d+\.\d+|\d+|[^\W\d_]+", text)


def chunk_text(chunk):
    """The text we search over: section title + content.
    .get() keeps this working for page chunks, which have no 'section' field."""
    return f"{chunk.get('section', '')}\n{chunk['content']}"


class Searcher:
    def __init__(self, version="sections"):
        self.version = version
        self.chunks_file = CHUNK_FILES[version]
        self.embeddings_file = f"data/course_materials/embeddings_{version}.npy"

        # 1. Load chunks
        with open(self.chunks_file) as f:
            self.chunks = [json.loads(line) for line in f]
        print(f"Loaded {len(self.chunks)} chunks from {self.chunks_file}")

        # 2. Dense search: embedding model + chunk embeddings (loaded from file if up to date)
        self.model = SentenceTransformer(MODEL_NAME)
        self.embeddings = self._load_or_build_embeddings()

        # 3. Keyword search: BM25 index (builds in well under a second, so no need to save it)
        self.bm25 = BM25Okapi([tokenize(chunk_text(c)) for c in self.chunks])

        # 4. Reranker: loaded the first time mode="rerank" is used
        self._reranker = None

    @property
    def reranker(self):
        """The cross-encoder, or False if it can't be loaded (then rerank falls back to hybrid, with a warning)."""
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(RERANK_MODEL, max_length=512)
            except Exception as error:   # not downloaded yet and offline, or no network
                print(f"WARNING: reranker {RERANK_MODEL} could not be loaded ({type(error).__name__}); "
                      "rerank searches use plain hybrid search. Download it once without HF_HUB_OFFLINE=1.")
                self._reranker = False
        return self._reranker

    # ---------- setup ----------

    def _embeddings_are_up_to_date(self):
        """Saved file exists, is newer than the chunks file, and has one row per chunk."""
        if not os.path.exists(self.embeddings_file):
            return False
        if os.path.getmtime(self.embeddings_file) < os.path.getmtime(self.chunks_file):
            return False
        return len(np.load(self.embeddings_file)) == len(self.chunks)

    def _load_or_build_embeddings(self):
        if self._embeddings_are_up_to_date():
            print(f"Loaded saved embeddings from {self.embeddings_file}")
            return np.load(self.embeddings_file)
        embeddings = self.model.encode(
            [chunk_text(c) for c in self.chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        np.save(self.embeddings_file, embeddings)
        print(f"Embeddings generated and saved to {self.embeddings_file}")
        return embeddings

    # ---------- the three scoring methods ----------

    def dense_scores(self, question):
        """Cosine similarity between the question and every chunk (higher = closer meaning)."""
        q = self.model.encode([QUERY_PREFIX + question], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.embeddings @ q

    def relevance(self, question, current_lab):
        """How well the BEST chunk in scope matches the question: its cosine similarity (about 0 to 1).
        Used for the tutor's "I don't know" check. Only chunks from the current lab or earlier count."""
        allowed = [i for i, c in enumerate(self.chunks) if min(c["lab_ids"]) <= current_lab]
        return float(self.dense_scores(question)[allowed].max())

    def bm25_scores(self, question):
        """BM25 keyword score for every chunk (higher = more shared rare words)."""
        return self.bm25.get_scores(tokenize(question))

    @staticmethod
    def rrf_scores(rankings, n):
        """Reciprocal Rank Fusion: each ranking gives a chunk 1 / (RRF_K + its rank).
        A chunk near the top of EITHER ranking ends up near the top of the merged one."""
        fused = np.zeros(n)
        for ranking in rankings:
            for rank, i in enumerate(ranking, start=1):
                fused[i] += 1.0 / (RRF_K + rank)
        return fused

    # ---------- main entry point ----------

    def search(self, question, current_lab, mode="hybrid", top_k=3, log=True, section=None):
        """Return the top_k chunks as a list of dicts: chunk fields + 'score' + 'mode'."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        asked = question
        question = expand_abbreviations(question)

        # Lab-aware scope: only chunks from the current lab or earlier ones
        allowed = [i for i, c in enumerate(self.chunks) if min(c["lab_ids"]) <= current_lab]

        if section:
            def matches_section(chunk):
                heading = (chunk.get("section") or "").split(maxsplit=1)
                return current_lab in chunk["lab_ids"] and bool(heading) and (
                    heading[0] == section or heading[0].startswith(section + ".")
                )

            matching = [i for i in allowed if matches_section(self.chunks[i])]
            if matching:
                allowed = matching

        def rank(scores):
            return sorted(allowed, key=lambda i: scores[i], reverse=True)

        if mode == "dense":
            scores = self.dense_scores(question)
        elif mode == "bm25":
            scores = self.bm25_scores(question)
        else:  # hybrid, and the shortlist for rerank
            scores = self.rrf_scores(
                [rank(self.dense_scores(question)), rank(self.bm25_scores(question))],
                len(self.chunks),
            )

        order = rank(scores)
        if mode == "rerank" and self.reranker:
            shortlist = order[:RERANK_CANDIDATES]
            pair_scores = self.reranker.predict([(question, chunk_text(self.chunks[i])) for i in shortlist],
                                                show_progress_bar=False)
            scores = np.full(len(self.chunks), -np.inf)
            scores[shortlist] = pair_scores
            order = sorted(shortlist, key=lambda i: scores[i], reverse=True)

        results = [{**self.chunks[i], "score": float(scores[i]), "mode": mode} for i in order[:top_k]]

        if log:
            self._log(asked, current_lab, mode, results)
        return results

    def _log(self, question, current_lab, mode, results):
        """Append this search and its top results to the log file."""
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        entry = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "chunks": self.version,
            "mode": mode,
            "lab": current_lab,
            "question": question,
            "results": [
                {"chunk_id": r["chunk_id"], "section": r.get("section"), "page": r["page"],
                 "score": round(r["score"], 4)}
                for r in results
            ],
        }
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ---------- interactive testing ----------

def print_results(results):
    for r in results:
        print("\n" + "=" * 60)
        print(f"[{r['mode']}]  score {r['score']:.4f}")
        print("SOURCE: ", r["source"], " PAGE:", r["page"])
        print("SECTION:", r.get("section", "-"))
        print("TEXT:   ", r["content"][:400].replace("\n", " "), "...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search ECE110 course chunks.")
    parser.add_argument("--chunks", choices=list(CHUNK_FILES), default="sections")
    parser.add_argument("--mode", choices=MODES + ["all"], default="hybrid")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    searcher = Searcher(args.chunks)
    modes = MODES if args.mode == "all" else [args.mode]

    while True:
        question = input("\nAsk a question (or type quit): ").strip()
        if question.lower() == "quit":
            break
        lab = int(input("Current lab: "))

        for mode in modes:
            if len(modes) > 1:
                print(f"\n########## {mode.upper()} ##########")
            print_results(searcher.search(question, lab, mode=mode, top_k=args.top_k))

    print(f"\nAll searches were saved to {LOG_FILE}")