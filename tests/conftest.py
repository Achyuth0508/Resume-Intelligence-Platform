import hashlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.ml.role_classifier import RoleClassifier, build_tfidf_pipeline, load_dataset, TRAIN_PATH
from app.nlp.skills import get_taxonomy
from app.pipeline import AnalysisService

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


class HashingEmbedder:
    name = "hashing-test-embedder"

    def __init__(self, dimension: int = 256):
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9+#]+", text.lower()):
                matrix[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)


class FakeLLMBackend:
    def __init__(self, payload: str | Exception):
        self.payload = payload
        self.calls = 0

    def generate_json(self, prompt: str) -> str:
        self.calls += 1
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


@pytest.fixture(scope="session")
def taxonomy():
    return get_taxonomy()


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def role_classifier():
    texts, labels = load_dataset(TRAIN_PATH)
    return RoleClassifier(build_tfidf_pipeline("tfidf_logreg").fit(texts, labels), "tfidf_logreg")


@pytest.fixture(scope="session")
def test_settings():
    return Settings(gemini_api_key=None, preload_models=False, use_skill_ner=False)


@pytest.fixture()
def service(test_settings, taxonomy, embedder, role_classifier):
    return AnalysisService(test_settings, taxonomy, lambda: embedder, role_classifier)


@pytest.fixture(scope="session")
def sample_resume_text():
    return (SAMPLES / "sample_resume.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def sample_jd_text():
    return (SAMPLES / "sample_jd.txt").read_text(encoding="utf-8")


def make_pdf(text: str) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    y = 800
    for line in text.split("\n"):
        pdf.drawString(40, y, line.replace("•", "-"))
        y -= 14
        if y < 40:
            pdf.showPage()
            y = 800
    pdf.save()
    return buffer.getvalue()


@pytest.fixture(scope="session")
def sample_pdf(sample_resume_text):
    return make_pdf(sample_resume_text)
