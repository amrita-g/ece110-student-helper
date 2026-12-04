"""Train the answer-or-abstain classifier and save it to models/answerability.joblib.

Data: the labeled questions tune_threshold.py uses (seed examples + retrieval benchmark: covered = 1,
not covered / off-topic = 0), minus every question that also appears in the held-out test set
(data/validation/tutor_test_questions.jsonl), so the assistant's evaluation stays fair.
Model: standardized features -> logistic regression with balanced class weights (the classes are
imbalanced: about 4 covered questions for every not-covered one). Probability threshold 0.5.
Validation: repeated stratified 5-fold cross-validation, reported before the final fit on all data.

Run from the project folder:
    HF_HUB_OFFLINE=1 python -B -m src.training.train_answerability
Writes models/answerability.joblib and results/3_answer_gate/answerability_training.json.
"""
import json
from pathlib import Path
import re
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from answerability import FEATURES, MODEL_FILE, features  # noqa: E402
from search import Searcher  # noqa: E402

SEED_FILE = Path("data/train/seed_examples.jsonl")
RETRIEVAL_FILE = Path("data/train/retrieval_questions.jsonl")
TEST_FILE = Path("data/validation/tutor_test_questions.jsonl")
REPORT = Path("results/3_answer_gate/answerability_training.json")
COVERED = {"answer_directly": 1, "hint_only": 1, "say_insufficient": 0, "decline_out_of_scope": 0}
THRESHOLD = 0.5


def normalized(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def load_questions():
    test = {normalized(json.loads(line)["question"]) for line in TEST_FILE.open(encoding="utf-8") if line.strip()}
    questions = {}
    for line in SEED_FILE.open(encoding="utf-8"):
        if line.strip():
            example = json.loads(line)
            if not example.get("history") and example["behavior"] in COVERED:
                questions[example["question"]] = (int(example["lab"]), COVERED[example["behavior"]])
    for line in RETRIEVAL_FILE.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            questions.setdefault(row["question"], (int(row["current_lab"]), 1))
    return [(q, lab, label) for q, (lab, label) in questions.items() if normalized(q) not in test]


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def main():
    searcher = Searcher("sections")
    data = load_questions()
    X = np.array([features(searcher, q, lab) for q, lab, _ in data])
    y = np.array([label for _, _, label in data])
    print(f"{len(y)} questions: {int(y.sum())} covered, {int((1 - y).sum())} not covered")

    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    scores = {"balanced_accuracy": [], "auc": [], "not_covered_caught": [], "covered_refused": []}
    for train, val in folds.split(X, y):
        model = make_model().fit(X[train], y[train])
        probability = model.predict_proba(X[val])[:, 1]
        predicted = (probability >= THRESHOLD).astype(int)
        scores["balanced_accuracy"].append(balanced_accuracy_score(y[val], predicted))
        scores["auc"].append(roc_auc_score(y[val], probability))
        scores["not_covered_caught"].append(float((predicted[y[val] == 0] == 0).mean()))
        scores["covered_refused"].append(float((predicted[y[val] == 1] == 0).mean()))
    cv = {k: {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)} for k, v in scores.items()}
    for name, value in cv.items():
        print(f"  CV {name:20} {value['mean']:.3f} ± {value['std']:.3f}")

    model = make_model().fit(X, y)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "threshold": THRESHOLD}, MODEL_FILE)
    weights = dict(zip(FEATURES, np.round(model[-1].coef_[0], 3).tolist()))
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps({"questions": len(y), "covered": int(y.sum()), "not_covered": int((1 - y).sum()),
                                  "threshold": THRESHOLD, "cross_validation": cv,
                                  "standardized_weights": weights}, indent=2))
    print(f"Saved {MODEL_FILE} and {REPORT}")
    print("Standardized weights (bigger = more evidence the manual covers it):")
    for name, w in sorted(weights.items(), key=lambda item: -abs(item[1])):
        print(f"  {name:16} {w:+.3f}")


if __name__ == "__main__":
    main()
