# Retrieval Evaluation

How we chose the chunking and search method. Every number below is read from the saved results in
[results/2_retrieval/](../results/2_retrieval/).

## Setup

- **Questions:** 50 questions in `data/train/retrieval_questions.jsonl`, each with the exact manual sentence(s)
  that answer it.
- **Chunking:** page-based (`process_pdfs_pages.py`, 131 chunks, lab manual PDFs only) vs section-based
  (`process_pdfs_sections.py`, 104 chunks: 91 from the lab manuals plus 13 from the Lab 3 slides).
- **Search:** dense (BGE-small embeddings), BM25 (keywords), and hybrid (both, merged with Reciprocal Rank
  Fusion, k = 60).
- **Metrics:** Hit@1 (a correct chunk ranked first), Hit@3 (in the top 3), MRR@5 (mean reciprocal rank of the first
  correct chunk in the top 5), and mean search time.
- **Script:** `src/evaluation/evaluate_retrieval_v2.py`

## Fixing the scoring first

In the first version of the benchmark, a chunk counted as correct only if it contained the answer sentence exactly
(after lowercasing and collapsing whitespace). Error analysis showed this was biased against section chunks: the
answer sentences had been copied from the page-chunk text, including PDF extraction artifacts such as words split
across lines ("elec- trical", "exper- iments"). The section chunker repairs those artifacts, so for 7 of the 50
questions (q003, q006, q013, q016, q017, q018, q027) the answer could not match any section chunk exactly, however
well the search worked. Page-based chunking with hybrid search looked best, but only because of this.

We changed the matching so that both chunk types are scored on equal terms:

1. **Exact match after normalization:** lowercase, re-join hyphen-split words, and ignore spaces and punctuation.
2. **Content-word overlap fallback:** a chunk also counts if it contains at least 80% of the answer's content words
   (stopwords removed). This applies only to answers with 8 or more content words, so short answers cannot match an
   unrelated chunk by chance. It covers evidence that the two chunkers format differently (e.g. code listings) or
   that is split across two chunks.

Before scoring, the script checks whether each chunk set *can* answer every question
([chunking_coverage.csv](../results/2_retrieval/chunking_coverage.csv)). Both reach 50/50: all page matches and 49
section matches are exact after normalization, and one section match uses the overlap rule. We checked every
match accepted by the overlap rule by hand and found no false positives.

## Results: chunking × search method

From [retrieval_summary.csv](../results/2_retrieval/retrieval_summary.csv), 50 questions:

| Chunks | Search | Hit@1 | Hit@3 | MRR@5 | Search time (ms) |
|---|---|---|---|---|---|
| **sections** | **hybrid** | **0.72** | 0.92 | **0.82** | 6.9 |
| sections | bm25 | 0.68 | 0.86 | 0.77 | 0.1 |
| sections | dense | 0.66 | **0.96** | 0.81 | 6.9 |
| pages | hybrid | 0.64 | 0.94 | 0.78 | 8.2 |
| pages | bm25 | 0.62 | 0.82 | 0.72 | 0.2 |
| pages | dense | 0.54 | 0.84 | 0.71 | 7.1 |

- **Section chunks lead on Hit@1 and MRR@5 for all three search methods.** Hit@1 matters most here, because the
  top-ranked passage has the most influence on the answer.
- **Hybrid search gives the best Hit@1 and MRR@5 for both chunk types**, combining dense retrieval (meaning) with
  BM25 (exact terms such as pin numbers, `Serial2`, or `1500µs`).
- **Decision:** the assistant uses **section chunks with hybrid search**.

## Adding the reranker

The shipped assistant reranks the top 20 hybrid results with a cross-encoder (BAAI/bge-reranker-base). From
[retrieval_summary_general_lab_manual_questions.csv](../results/2_retrieval/retrieval_summary_general_lab_manual_questions.csv),
on the 30 answerable questions with source annotations in the general50 set, section chunks:

| Search | Hit@1 | Hit@3 | MRR@5 | Search time (ms) |
|---|---|---|---|---|
| hybrid | 0.83 | 0.97 | 0.89 | 7.5 |
| **hybrid + reranker** | **0.97** | 0.97 | **0.97** | 874 |

The reranker moves the right passage to first place far more often, at a cost of under a second per search.

## A second check on more questions

[retrieval_seeds_summary.csv](../results/2_retrieval/retrieval_seeds_summary.csv) scores search on 223 training
seed questions by exact chunk ID (no text matching), using section chunks (`src/evaluation/evaluate_retrieval_seeds.py`):

| Search | Hit@1 | Hit@3 | MRR@5 |
|---|---|---|---|
| dense | 0.56 | 0.80 | 0.69 |
| bm25 | 0.67 | 0.83 | 0.75 |
| hybrid | 0.67 | 0.85 | 0.76 |

On this larger set, hybrid ties BM25 on Hit@1 and is ahead on Hit@3 and MRR@5; the misses are listed in
`retrieval_seeds_misses.csv` for review.

## Limitations

- With 50 questions, a difference of 0.06 is only 3 questions, so the chunking and search differences are suggestive
  rather than conclusive; the reranker result is on 30 questions.
- The section index includes the 13 Lab 3 slide chunks and the page index does not, so the two chunk types are not
  searched over exactly the same material.
- Section chunking splits very long paragraphs line by line, which can cut a sentence across two chunks (q027).
