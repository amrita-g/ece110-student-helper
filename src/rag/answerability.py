"""Answer or abstain: does the lab manual cover this question?

A small classifier combines evidence from two retrieval models instead of one similarity threshold:
  dense     BGE-small cosine similarity: best passage, gap to the second best, mean of the top 3
  bm25      BM25 keyword score: best passage, and per question word
  coverage  share of the question's key terms found in the top-3 passages / anywhere the lab can see,
            and how many key terms the question has
These are the same features src/evaluation/check_answerability.py measured (CV balanced accuracy
0.86 vs 0.75 for the best single threshold). Train it with:
    HF_HUB_OFFLINE=1 python -B -m src.training.train_answerability
which saves models/answerability.joblib; the assistant uses it automatically when that file exists.
"""
from pathlib import Path

import numpy as np

from search import tokenize
from text_utils import coverage, key_terms

ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = ROOT / "models/answerability.joblib"
FEATURES = ["dense_top1", "dense_gap", "dense_top3_mean", "bm25_top1", "bm25_per_term",
            "coverage_top3", "coverage_all", "key_terms"]


def features(searcher, question, lab):
    """The feature vector (in FEATURES order) for one question in one lab."""
    allowed = np.array([min(c["lab_ids"]) <= lab for c in searcher.chunks])
    dense = np.sort(searcher.dense_scores(question)[allowed])[::-1]
    bm25 = np.sort(searcher.bm25_scores(question)[allowed])[::-1]
    top3 = searcher.search(question, lab, mode="hybrid", top_k=3, log=False)
    scope = [c for c, ok in zip(searcher.chunks, allowed) if ok]
    values = {
        "dense_top1": dense[0],
        "dense_gap": dense[0] - dense[1],
        "dense_top3_mean": dense[:3].mean(),
        "bm25_top1": bm25[0],
        "bm25_per_term": bm25[0] / max(len(tokenize(question)), 1),
        "coverage_top3": coverage(question, top3),
        "coverage_all": coverage(question, scope),
        "key_terms": len(key_terms(question)),
    }
    return np.array([values[name] for name in FEATURES], dtype=float)


class ClassifierGate:
    """Answer if the trained classifier's probability that the manual covers the question >= its threshold."""
    def __init__(self, path=MODEL_FILE):
        import joblib
        saved = joblib.load(path)
        if saved["features"] != FEATURES:
            raise ValueError(f"{path} was trained with different features; retrain it.")
        self.model, self.threshold = saved["model"], saved["threshold"]
        self.last_probability = None

    def probability(self, question, lab, searcher):
        return float(self.model.predict_proba(features(searcher, question, lab).reshape(1, -1))[0, 1])

    def __call__(self, question, lab, passages, searcher):
        self.last_probability = self.probability(question, lab, searcher)
        return self.last_probability >= self.threshold
