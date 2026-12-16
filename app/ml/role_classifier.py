import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from app.config import DATASETS_DIR, MODELS_DIR
from app.ml.embeddings import Embedder

logger = logging.getLogger(__name__)

ROLES = [
    "AI/ML Engineer",
    "Data Scientist",
    "Data Analyst",
    "NLP Engineer",
    "Backend Developer",
    "Full Stack Developer",
    "Software Development Engineer",
]
TFIDF_MODELS = ("tfidf_nb", "tfidf_logreg", "tfidf_svm")
EMBEDDING_MODELS = ("embed_logreg",)
TRAIN_PATH = DATASETS_DIR / "roles_synthetic.jsonl"
ARTIFACT_PATH = MODELS_DIR / "role_classifier.joblib"


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                texts.append(record["text"])
                labels.append(record["label"])
    return texts, labels


def _vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.9, lowercase=True, strip_accents="unicode")


def build_tfidf_pipeline(kind: str, seed: int = 0) -> Pipeline:
    if kind == "tfidf_nb":
        classifier = ComplementNB(alpha=0.5)
    elif kind == "tfidf_logreg":
        classifier = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced", random_state=seed)
    elif kind == "tfidf_svm":
        classifier = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=seed), cv=3)
    else:
        raise ValueError(f"Unknown TF-IDF model '{kind}'")
    return Pipeline([("tfidf", _vectorizer()), ("clf", classifier)])


class EmbeddingRoleClassifier:
    def __init__(self, embedder: Embedder, seed: int = 0):
        self.embedder = embedder
        self.clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=seed)

    def fit(self, texts: list[str], labels: list[str]) -> "EmbeddingRoleClassifier":
        self.clf.fit(self.embedder.encode(texts), labels)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self.embedder.encode(texts))

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict(self.embedder.encode(texts))


def build_model(kind: str, embedder: Embedder | None = None, seed: int = 0):
    if kind in TFIDF_MODELS:
        return build_tfidf_pipeline(kind, seed)
    if kind in EMBEDDING_MODELS:
        if embedder is None:
            raise ValueError("An embedder is required for embedding-based classifiers.")
        return EmbeddingRoleClassifier(embedder, seed)
    raise ValueError(f"Unknown classifier '{kind}'")


@dataclass
class RolePrediction:
    role: str
    probability: float


@dataclass
class RoleResult:
    predictions: list[RolePrediction]
    model: str
    supporting_terms: list[str]


class RoleClassifier:
    def __init__(self, model, kind: str, metadata: dict | None = None):
        self.model = model
        self.kind = kind
        self.metadata = metadata or {}

    def predict(self, text: str, top_k: int = 3) -> RoleResult:
        probabilities = self.model.predict_proba([text])[0]
        classes = list(self.model.classes_)
        order = np.argsort(probabilities)[::-1][:top_k]
        predictions = [RolePrediction(classes[i], round(float(probabilities[i]), 4)) for i in order]
        return RoleResult(predictions=predictions, model=self.kind, supporting_terms=self.explain(text, predictions[0].role))

    def explain(self, text: str, role: str, top_n: int = 8) -> list[str]:
        if self.kind != "tfidf_logreg":
            return []
        vectorizer: TfidfVectorizer = self.model.named_steps["tfidf"]
        classifier: LogisticRegression = self.model.named_steps["clf"]
        row = vectorizer.transform([text])
        class_index = list(classifier.classes_).index(role)
        contributions = row.multiply(classifier.coef_[class_index]).tocsr()
        if contributions.nnz == 0:
            return []
        features = vectorizer.get_feature_names_out()
        pairs = sorted(zip(contributions.indices, contributions.data), key=lambda p: p[1], reverse=True)
        return [features[i] for i, value in pairs[:top_n] if value > 0]


def train_and_save(kind: str = "tfidf_logreg", path: Path = ARTIFACT_PATH) -> RoleClassifier:
    if kind not in TFIDF_MODELS:
        raise ValueError("Only TF-IDF classifiers are persisted; embedding classifiers depend on the runtime embedder.")
    texts, labels = load_dataset(TRAIN_PATH)
    model = build_tfidf_pipeline(kind).fit(texts, labels)
    metadata = {"kind": kind, "train_size": len(texts), "train_data": TRAIN_PATH.name, "data_note": "synthetic"}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": metadata}, path)
    logger.info("Trained %s role classifier on %d synthetic examples", kind, len(texts))
    return RoleClassifier(model, kind, metadata)


@lru_cache(maxsize=1)
def get_role_classifier(kind: str = "tfidf_logreg") -> RoleClassifier:
    if ARTIFACT_PATH.exists():
        bundle = joblib.load(ARTIFACT_PATH)
        if bundle["metadata"].get("kind") == kind:
            return RoleClassifier(bundle["model"], kind, bundle["metadata"])
    return train_and_save(kind)
