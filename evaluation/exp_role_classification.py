import json
import warnings

import numpy as np
from common import DATASETS, bootstrap_ci, load_jsonl, save_result
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from app.config import settings
from app.ml.embeddings import get_embedder
from app.ml.role_classifier import EMBEDDING_MODELS, ROLES, TFIDF_MODELS, build_model

warnings.filterwarnings("ignore")

DESCRIPTIONS = {
    "tfidf_nb": "TF-IDF (1-2 grams) + Complement Naive Bayes (baseline)",
    "tfidf_logreg": "TF-IDF (1-2 grams) + Logistic Regression (served model)",
    "tfidf_svm": "TF-IDF (1-2 grams) + Linear SVM (Platt-calibrated)",
    "embed_logreg": "MiniLM sentence embedding + Logistic Regression",
}


def _metrics(y_true: list[str], y_pred: list[str]) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4), "macro_precision": round(precision, 4), "macro_recall": round(recall, 4), "macro_f1": round(f1, 4)}


def load_test_set() -> tuple[list[str], list[str]]:
    heldout = load_jsonl(DATASETS / "roles_heldout.jsonl")
    matching = json.loads((DATASETS / "matching_eval.json").read_text(encoding="utf-8"))["resumes"]
    texts = [r["text"] for r in heldout] + [r["text"] for r in matching]
    labels = [r["label"] for r in heldout] + [r["role"] for r in matching]
    return texts, labels


def leakage_check(train: list[str], test: list[str]) -> float:
    vectorizer = TfidfVectorizer().fit(train + test)
    similarity = (vectorizer.transform(test) @ vectorizer.transform(train).T).toarray()
    return round(float(similarity.max()), 4)


def evaluate() -> dict:
    train = load_jsonl(DATASETS / "roles_synthetic.jsonl")
    x_train = [r["text"] for r in train]
    y_train = [r["label"] for r in train]
    x_test, y_test = load_test_set()
    embedder = get_embedder(settings.embedding_model)

    results = {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for kind in TFIDF_MODELS + EMBEDDING_MODELS:
        fold_scores = []
        for train_idx, val_idx in folds.split(x_train, y_train):
            model = build_model(kind, embedder).fit([x_train[i] for i in train_idx], [y_train[i] for i in train_idx])
            predicted = list(model.predict([x_train[i] for i in val_idx]))
            fold_scores.append(_metrics([y_train[i] for i in val_idx], predicted))
        model = build_model(kind, embedder).fit(x_train, y_train)
        predicted = list(model.predict(x_test))
        correct = [float(p == t) for p, t in zip(predicted, y_test)]
        results[kind] = {
            "description": DESCRIPTIONS[kind],
            "cv_synthetic": {k: {"mean": round(float(np.mean([f[k] for f in fold_scores])), 4), "std": round(float(np.std([f[k] for f in fold_scores])), 4)} for k in fold_scores[0]},
            "heldout_handwritten": {**_metrics(y_test, predicted), "accuracy_95ci": bootstrap_ci(correct)},
            "confusion_matrix": confusion_matrix(y_test, predicted, labels=ROLES).tolist(),
            "errors": [{"true": t, "predicted": p, "text": x[:120]} for x, t, p in zip(x_test, y_test, predicted) if t != p],
        }
    return {
        "train": {"file": "roles_synthetic.jsonl", "size": len(x_train), "note": "template-generated synthetic data"},
        "test": {"files": ["roles_heldout.jsonl", "matching_eval.json (resumes)"], "size": len(x_test), "note": "hand-written, never used for training or model selection"},
        "max_tfidf_cosine_test_to_train": leakage_check(x_train, x_test),
        "labels": ROLES,
        "results": results,
    }


if __name__ == "__main__":
    output = evaluate()
    save_result("role_classification", output)
    print("max test-train cosine:", output["max_tfidf_cosine_test_to_train"])
    for kind, r in output["results"].items():
        cv, ho = r["cv_synthetic"], r["heldout_handwritten"]
        print(f"{kind:<13} CV F1={cv['macro_f1']['mean']:.3f}±{cv['macro_f1']['std']:.3f}  held-out acc={ho['accuracy']:.3f} {ho['accuracy_95ci']} F1={ho['macro_f1']:.3f}")
