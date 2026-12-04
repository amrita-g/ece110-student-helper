"""Feasibility check for the "lab manual assistant" plan: answer from the manual, or say it doesn't cover it.

The plan depends on two things, and this script measures both before anything is rebuilt:

  1. ANSWER OR ABSTAIN: can a small trained classifier decide "the manual covers this" better than
     the current single threshold (relevance >= 0.53, which catches only ~22% of not-covered questions)?
     Features come from several models: BGE dense similarity, BM25 keyword scores, key-term coverage,
     and optionally a cross-encoder reranker (--reranker). Combining them is the "ensemble" idea.
  2. RETRIEVAL CEILING: for test questions the manual DOES answer, does search put the evidence
     sentence in the top 3 / top 5 chunks? If not, no classifier or LLM can fix it.

No LLM is used, so this runs in a few minutes with the normal .venv (no MLX needed).

Data (nothing new needs to be labeled):
  train / validation: the 230 labeled questions tune_threshold.py uses (seed examples + retrieval
                      benchmark), minus any question that also appears in the test set
                      -> repeated 5-fold stratified cross-validation
  held-out test:      data/validation/tutor_test_questions.jsonl
                      answer_directly / hint_only = covered by the manual (1)
                      say_insufficient / decline_out_of_scope = not covered (0)
                      ask_clarification is skipped (neither label fits)

Run from the project folder:
    HF_HUB_OFFLINE=1 python -B -m src.evaluation.check_answerability
    python -B -m src.evaluation.check_answerability --reranker     # also scores BAAI/bge-reranker-base
                                                                   # (downloads ~1 GB the first time)
Writes results/3_answer_gate/answerability_check/:
    summary.csv            cross-validation and test results for every method
    ablation.csv           the classifier with feature groups added one at a time
    test_predictions.csv   every test question: label, features, each method's decision
    retrieval_ceiling.csv  whether the evidence sentence was retrieved, per answerable test question
    roc.png                ROC curves (if matplotlib is installed)
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from search import Searcher, chunk_text, tokenize  # noqa: E402
from text_utils import coverage, key_terms  # noqa: E402

SEED_FILE = Path("data/train/seed_examples.jsonl")
RETRIEVAL_FILE = Path("data/train/retrieval_questions.jsonl")
TEST_FILE = Path("data/validation/tutor_test_questions.jsonl")
THRESHOLD_FILE = Path("data/course_materials/relevance_threshold.json")
OUT_DIR = Path("results/3_answer_gate/answerability_check")
RERANKER = "BAAI/bge-reranker-base"

COVERED = {"answer_directly": 1, "hint_only": 1, "say_insufficient": 0, "decline_out_of_scope": 0}
FEATURE_GROUPS = {
    "dense": ["dense_top1", "dense_gap", "dense_top3_mean"],
    "bm25": ["bm25_top1", "bm25_per_term"],
    "coverage": ["coverage_top3", "coverage_all", "key_terms"],
    "reranker": ["rerank_top1"],
}


# ---------- data ----------

def normalized(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def load_train():
    """The questions tune_threshold.py uses: (question, lab, label)."""
    questions = {}
    for line in SEED_FILE.open(encoding="utf-8"):
        if not line.strip():
            continue
        example = json.loads(line)
        if example.get("history") or example["behavior"] not in COVERED:
            continue
        questions[example["question"]] = (int(example["lab"]), COVERED[example["behavior"]])
    for line in RETRIEVAL_FILE.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            questions.setdefault(row["question"], (int(row["current_lab"]), 1))
    return [(q, lab, label) for q, (lab, label) in questions.items()]


def load_test():
    rows = [json.loads(line) for line in TEST_FILE.open(encoding="utf-8") if line.strip()]
    return [r for r in rows if r["expected_behavior"] in COVERED]


# ---------- features ----------

class Featurizer:
    def __init__(self, use_reranker):
        self.searcher = Searcher("sections")
        self.reranker = None
        if use_reranker:
            from sentence_transformers import CrossEncoder
            try:
                self.reranker = CrossEncoder(RERANKER)
                print(f"Loaded reranker {RERANKER}")
            except Exception as error:   # offline and not downloaded yet, etc.
                print(f"Reranker unavailable ({type(error).__name__}: {error}); continuing without it.")

    def features(self, question, lab):
        """Returns (feature dict, top-3 hybrid chunks, top-5 hybrid chunks)."""
        s = self.searcher
        allowed = np.array([min(c["lab_ids"]) <= lab for c in s.chunks])
        dense = np.sort(s.dense_scores(question)[allowed])[::-1]
        bm25 = np.sort(s.bm25_scores(question)[allowed])[::-1]
        top5 = s.search(question, lab, mode="hybrid", top_k=5, log=False)
        top3 = top5[:3]
        scope = [c for c, ok in zip(s.chunks, allowed) if ok]
        row = {
            "dense_top1": dense[0],
            "dense_gap": dense[0] - dense[1],
            "dense_top3_mean": dense[:3].mean(),
            "bm25_top1": bm25[0],
            "bm25_per_term": bm25[0] / max(len(tokenize(question)), 1),
            "coverage_top3": coverage(question, top3),
            "coverage_all": coverage(question, scope),
            "key_terms": len(key_terms(question)),
        }
        if self.reranker is not None:
            row["rerank_top1"] = float(np.max(self.reranker.predict([(question, chunk_text(c)) for c in top5])))
        return row, top3, top5


# ---------- methods ----------

class FixedThreshold:
    """The current tutor: answer if the best dense similarity >= the saved threshold."""
    def __init__(self, threshold):
        self.threshold = threshold

    def fit(self, X, y, names):
        self.col = names.index("dense_top1")
        return self

    def score(self, X):
        return X[:, self.col]

    def predict(self, X):
        return (self.score(X) >= self.threshold).astype(int)


class TunedThreshold(FixedThreshold):
    """Same single feature, threshold re-chosen on the training fold for best balanced accuracy."""
    def __init__(self):
        super().__init__(None)

    def fit(self, X, y, names):
        super().fit(X, y, names)
        values = np.unique(X[:, self.col])
        self.threshold = max(values, key=lambda t: balanced_accuracy_score(y, (X[:, self.col] >= t).astype(int)))
        return self


class Model:
    """A scikit-learn classifier on a chosen set of feature columns."""
    def __init__(self, make, columns):
        self.make, self.columns = make, columns

    def fit(self, X, y, names):
        self.idx = [names.index(c) for c in self.columns]
        self.model = self.make().fit(X[:, self.idx], y)
        return self

    def score(self, X):
        return self.model.predict_proba(X[:, self.idx])[:, 1]

    def predict(self, X):
        return self.model.predict(X[:, self.idx])


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def forest():
    return RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=3,
                                  class_weight="balanced", random_state=0)


def metrics(y, predicted, scores):
    y, predicted = np.asarray(y), np.asarray(predicted)
    return {
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "not_covered_caught": float((predicted[y == 0] == 0).mean()),     # abstained when it should
        "answerable_refused": float((predicted[y == 1] == 0).mean()),     # wrongly said "not in the manual"
        "auc": roc_auc_score(y, scores) if len(set(y)) == 2 else float("nan"),
    }


def cross_validate(make_method, X, y, names, repeats=5):
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    results = []
    for train, val in folds.split(X, y):
        method = make_method().fit(X[train], y[train], names)
        results.append(metrics(y[val], method.predict(X[val]), method.score(X[val])))
    return {k: (np.mean([r[k] for r in results]), np.std([r[k] for r in results])) for k in results[0]}


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reranker", action="store_true", help=f"add {RERANKER} scores as a feature")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_rows = load_test()
    test_texts = {normalized(r["question"]) for r in test_rows}
    train = [t for t in load_train() if normalized(t[0]) not in test_texts]   # no test question in training
    print(f"Training/validation questions: {len(train)} "
          f"({sum(l for _, _, l in train)} covered, {sum(1 - l for _, _, l in train)} not covered)")
    print(f"Held-out test questions:       {len(test_rows)} "
          f"({sum(COVERED[r['expected_behavior']] for r in test_rows)} covered, "
          f"{sum(1 - COVERED[r['expected_behavior']] for r in test_rows)} not covered)\n")

    featurizer = Featurizer(args.reranker)
    names = [n for group in FEATURE_GROUPS.values() for n in group
             if n != "rerank_top1" or featurizer.reranker is not None]
    groups = {g: cols for g, cols in FEATURE_GROUPS.items() if g != "reranker" or featurizer.reranker is not None}

    print("Computing features...")
    train_features = [featurizer.features(q, lab)[0] for q, lab, _ in train]
    X_train = np.array([[feats[n] for n in names] for feats in train_features])
    y_train = np.array([label for _, _, label in train])
    test_features, ceiling = [], []
    for row in test_rows:
        feats, top3, top5 = featurizer.features(row["question"], int(row["current_lab"]))
        test_features.append([feats[n] for n in names])
        if row["expected_behavior"] == "answer_directly":
            evidence = [normalized(e.get("evidence_text", "")) for e in row.get("expected_sources", [])]
            evidence = [e for e in evidence if e]
            if evidence:
                found = lambda chunks: any(e in normalized(chunk_text(c)) for e in evidence for c in chunks)
                ceiling.append({"id": row["id"], "question": row["question"],
                                "in_top3": int(found(top3)), "in_top5": int(found(top5))})
    X_test = np.array(test_features)
    y_test = np.array([COVERED[r["expected_behavior"]] for r in test_rows])

    saved = json.loads(THRESHOLD_FILE.read_text())["threshold"]
    all_columns = [n for n in names]
    methods = {
        f"current threshold ({saved})": lambda: FixedThreshold(saved),
        "re-tuned threshold": TunedThreshold,
        "logistic regression (all features)": lambda: Model(logistic, all_columns),
        "random forest (all features)": lambda: Model(forest, all_columns),
    }

    summary = []
    print(f"\n{'method':38} {'CV bal.acc':>13} {'CV caught':>10} {'CV refused':>11} {'CV AUC':>7} | "
          f"{'test bal.acc':>12} {'caught':>7} {'refused':>8}")
    test_decisions = {}
    for name, make in methods.items():
        cv = cross_validate(make, X_train, y_train, names)
        fitted = make().fit(X_train, y_train, names)
        decided = fitted.predict(X_test)
        test_decisions[name] = decided
        test = metrics(y_test, decided, fitted.score(X_test))
        summary.append({"method": name,
                        **{f"cv_{k}": round(v[0], 3) for k, v in cv.items()},
                        **{f"cv_{k}_std": round(v[1], 3) for k, v in cv.items()},
                        **{f"test_{k}": round(v, 3) for k, v in test.items()}})
        print(f"{name:38} {cv['balanced_accuracy'][0]:.3f} ± {cv['balanced_accuracy'][1]:.2f} "
              f"{cv['not_covered_caught'][0]:>10.2f} {cv['answerable_refused'][0]:>11.2f} {cv['auc'][0]:>7.3f} | "
              f"{test['balanced_accuracy']:>12.3f} {test['not_covered_caught']:>7.2f} {test['answerable_refused']:>8.2f}")

    # Ablation: add one feature group at a time (preview of the rubric's ablation study)
    print("\nAblation (logistic regression, feature groups added one at a time):")
    ablation, columns = [], []
    for group, cols in groups.items():
        columns = columns + cols
        cv = cross_validate(lambda c=list(columns): Model(logistic, c), X_train, y_train, names)
        ablation.append({"features": " + ".join(list(groups)[:len(ablation) + 1]),
                         "cv_balanced_accuracy": round(cv["balanced_accuracy"][0], 3),
                         "cv_auc": round(cv["auc"][0], 3),
                         "cv_not_covered_caught": round(cv["not_covered_caught"][0], 3),
                         "cv_answerable_refused": round(cv["answerable_refused"][0], 3)})
        print(f"  {ablation[-1]['features']:35} bal.acc {ablation[-1]['cv_balanced_accuracy']:.3f}   "
              f"AUC {ablation[-1]['cv_auc']:.3f}")

    hit3 = np.mean([c["in_top3"] for c in ceiling]) if ceiling else float("nan")
    hit5 = np.mean([c["in_top5"] for c in ceiling]) if ceiling else float("nan")
    print(f"\nRetrieval ceiling on {len(ceiling)} answer_directly test questions with an evidence sentence:")
    print(f"  evidence in top 3: {hit3:.2f}    in top 5: {hit5:.2f}")

    # ---------- save ----------
    def write(name, rows):
        with (OUT_DIR / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write("summary.csv", summary)
    write("ablation.csv", ablation)
    if ceiling:
        write("retrieval_ceiling.csv", ceiling)
    write("test_predictions.csv", [
        {"id": r["id"], "question": r["question"], "covered": int(y),
         **{n: round(float(v), 4) for n, v in zip(names, x)},
         **{m: int(d[i]) for m, d in test_decisions.items()}}
        for i, (r, x, y) in enumerate(zip(test_rows, X_test, y_test))
    ])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
        fig, ax = plt.subplots(figsize=(5.5, 5))
        folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=0)
        for name, make in list(methods.items())[1:]:
            scores = np.zeros(len(y_train))
            for tr, va in folds.split(X_train, y_train):
                scores[va] = make().fit(X_train[tr], y_train[tr], names).score(X_train[va])
            fpr, tpr, _ = roc_curve(y_train, scores)
            ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_train, scores):.2f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle=":")
        ax.set_xlabel("Not-covered questions answered anyway (false positive rate)")
        ax.set_ylabel("Covered questions answered (true positive rate)")
        ax.set_title("Answer or abstain: cross-validated ROC")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "roc.png", dpi=150)
    except ImportError:
        print("(matplotlib not installed: no ROC plot)")

    # ---------- verdict ----------
    by_name = {row["method"]: row for row in summary}
    baseline = by_name["re-tuned threshold"]
    best = max((r for r in summary if "threshold" not in r["method"]), key=lambda r: (r["cv_balanced_accuracy"], r["cv_auc"]))
    current = by_name[f"current threshold ({saved})"]
    gain_cv = best["cv_balanced_accuracy"] - baseline["cv_balanced_accuracy"]
    gain_test = best["test_balanced_accuracy"] - baseline["test_balanced_accuracy"]
    classifier_ok = gain_cv >= 0.05 and gain_test >= -0.05   # the test set is small: one question moves it ~0.05
    retrieval_ok = hit3 >= 0.75

    print("\n================ VERDICT ================")
    print(f"Current system catches {current['test_not_covered_caught']:.0%} of not-covered test questions "
          f"and refuses {current['test_answerable_refused']:.0%} of covered ones.")
    print(f"Best classifier: {best['method']}: CV balanced accuracy {best['cv_balanced_accuracy']:.3f} "
          f"vs re-tuned threshold {baseline['cv_balanced_accuracy']:.3f} (gain {gain_cv:+.3f}); "
          f"test gain {gain_test:+.3f}.")
    print(f"  -> Answer-or-abstain classifier: {'WORTH BUILDING' if classifier_ok else 'NOT CLEARLY BETTER than a threshold'}"
          "  (rule: CV gain >= 0.05, and test not worse by more than 0.05)")
    print(f"  -> Retrieval: evidence in top 3 for {hit3:.0%} of answerable test questions: "
          f"{'GOOD ENOUGH' if retrieval_ok else 'THE BOTTLENECK, fix retrieval first (try --reranker)'}"
          "  (rule: >= 75%)")
    if classifier_ok and retrieval_ok:
        print("OVERALL: good path. The abstain decision can be learned and retrieval finds the evidence.")
    elif classifier_ok:
        print("OVERALL: promising, but improve retrieval (reranker, chunking) before rebuilding the rest.")
    elif retrieval_ok:
        print("OVERALL: retrieval is fine, but these features don't separate covered from not-covered questions "
              "well; you need better features (try --reranker) or more not-covered examples before committing.")
    else:
        print("OVERALL: not yet. Both the abstain decision and retrieval need work; rethink before rebuilding.")
    print(f"Caveat: only {int((y_train == 0).sum())} not-covered training and {int((y_test == 0).sum())} "
          "not-covered test questions, so differences under ~0.05 are noise.")
    print(f"\nSaved results to {OUT_DIR}/")


if __name__ == "__main__":
    main()
