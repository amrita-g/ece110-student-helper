# Retrieval Evaluation

## Retrieval: Chunking and Search Method Comparison

The tables below document the original scoring experiment and its first regrade. The [saved retrieval benchmark](../results/2_retrieval/retrieval_summary.csv) reports Hit@1 of **0.72** for section chunks with hybrid search. Use the saved benchmark for the reported result. The **0.74** below belongs to the earlier regrade.

We compared two chunking strategies and three search methods on the same
50 hand-written test questions (`data/train/retrieval_questions.jsonl`).
Each question records the exact sentence(s) in the lab manual that answer it.

- **Chunking:** page-based (`process_pdfs_pages.py`, 68 chunks) vs.
  section-based (`process_pdfs_sections.py`, 46 chunks)
- **Search:** dense (BGE-small embeddings), BM25 (keyword), and hybrid
  (both, merged with Reciprocal Rank Fusion)
- **Metrics:** Hit@1 (correct chunk ranked first), Hit@3 (correct chunk in
  the top 3), MRR@5 (mean reciprocal rank of the first correct chunk in the
  top 5), and mean search time

Evaluation script: `src/evaluation/evaluate_retrieval_v2.py`

#### Iteration 1: original scoring

A retrieved chunk counted as correct only if it contained the answer
sentence *exactly*, after lowercasing and collapsing whitespace.

| Chunks | Search | Hit@1 | Hit@3 | MRR@5 | Search time (ms) |
|---|---|---|---|---|---|
| pages | hybrid | **0.68** | **0.96** | **0.79** | 9.0 |
| pages | bm25 | 0.62 | 0.84 | 0.73 | 0.1 |
| pages | dense | 0.54 | 0.84 | 0.71 | 9.2 |
| sections | hybrid | 0.66 | 0.84 | 0.74 | 9.2 |
| sections | bm25 | 0.62 | 0.82 | 0.70 | 0.1 |
| sections | dense | 0.58 | 0.84 | 0.71 | 14.6 |

Page-based chunking with hybrid search appeared to be the best configuration.

#### Problem found: the scoring was biased against section chunks

Error analysis showed that the answer sentences had been copied from the
page-chunk text, including PDF extraction artifacts such as words split by
hyphens across lines ("elec- trical", "exper- iments"). The section chunker
repairs these artifacts, so for **7 of the 50 questions** (q003, q006, q013,
q016, q017, q018, q027) the answer sentence could not match *any* section
chunk exactly. Section-based retrieval was therefore capped at 43/50,
however well it searched, while page-based retrieval could reach 50/50.

#### Iteration 2: tolerant scoring

We changed the matching so that both chunk types are scored on equal terms:

1. **Exact match after normalization:** lowercase, re-join hyphen-split
   words, and ignore spaces and punctuation.
2. **Content-word overlap fallback:** a chunk also counts if it contains at
   least 80% of the answer's content words (stopwords removed). This applies
   only to answers with 8 or more content words, so that short answers
   cannot match an unrelated chunk by chance. It covers evidence that the two
   chunkers format differently (e.g. code listings) or that is split across
   two chunks.

Before scoring, the script now checks how many questions each chunk set
*can* answer. Both page and section chunks reach **50/50**. We manually
checked every match accepted by the fallback rule and found no false
positives.

| Chunks | Search | Hit@1 | Hit@3 | MRR@5 | Search time (ms) |
|---|---|---|---|---|---|
| **sections** | **hybrid** | **0.74** | 0.94 | **0.83** | 6.8 |
| sections | dense | 0.66 | **0.96** | 0.81 | 9.2 |
| sections | bm25 | 0.68 | 0.88 | 0.77 | 0.1 |
| pages | hybrid | 0.68 | **0.96** | 0.79 | 6.9 |
| pages | bm25 | 0.62 | 0.84 | 0.73 | 0.1 |
| pages | dense | 0.54 | 0.84 | 0.71 | 7.4 |

#### Findings

- **The page-chunk results did not change**, which confirms that the fix
  removed a bias against section chunks rather than inflating any scores.
- **Section chunks lead on Hit@1 and MRR@5 for all three search methods.**
  Hit@1 matters most for the tutor, because the top-ranked chunk has the
  most influence on the generated answer.
- **Hybrid search gives the best Hit@1 and MRR@5** for both chunk types,
  combining dense retrieval (meaning) with BM25 (exact terms such as pin
  numbers, `Serial2`, or `1500µs`).
- **Decision:** the tutor uses **section chunks with hybrid search**.
- **Limitation:** with 50 questions, a difference of 0.06 corresponds to
  only 3 questions, so these differences are suggestive rather than
  conclusive. Section chunking also has a known weakness: very long
  paragraphs are split line by line, which can cut a sentence across two
  chunks (q027).

