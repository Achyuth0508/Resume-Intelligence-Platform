import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
TAXONOMY_PATH = APP_DIR / "data" / "skills_taxonomy.json"
DATASETS_DIR = PROJECT_ROOT / "datasets"
MODELS_DIR = PROJECT_ROOT / "models"


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class QualityWeights:
    structure: float = 0.15
    bullet_impact: float = 0.30
    skill_evidence: float = 0.25
    project_depth: float = 0.30


@dataclass(frozen=True)
class CompatibilityWeights:
    required_skills: float = 0.45
    preferred_skills: float = 0.15
    requirement_coverage: float = 0.40


@dataclass(frozen=True)
class EvidenceCredit:
    demonstrated: float = 1.0
    listed: float = 0.6
    related: float = 0.35
    missing: float = 0.0


@dataclass(frozen=True)
class SimilarityCalibration:
    floor: float = 0.20
    ceiling: float = 0.60
    match_threshold: float = 0.45


@dataclass(frozen=True)
class Settings:
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    role_classifier: str = field(default_factory=lambda: os.getenv("ROLE_CLASSIFIER", "tfidf_logreg"))
    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or None)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    llm_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "45")))
    max_upload_mb: float = field(default_factory=lambda: float(os.getenv("MAX_UPLOAD_MB", "5")))
    max_pdf_pages: int = field(default_factory=lambda: int(os.getenv("MAX_PDF_PAGES", "6")))
    max_jd_chars: int = field(default_factory=lambda: int(os.getenv("MAX_JD_CHARS", "15000")))
    cors_origins: list[str] = field(default_factory=lambda: _env_list("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"))
    frontend_dist: str | None = field(default_factory=lambda: os.getenv("FRONTEND_DIST") or None)
    preload_models: bool = field(default_factory=lambda: _env_bool("PRELOAD_MODELS", True))
    use_skill_ner: bool = field(default_factory=lambda: _env_bool("USE_SKILL_NER", True))
    skill_ner_min_confidence: float = field(default_factory=lambda: float(os.getenv("SKILL_NER_MIN_CONFIDENCE", "0.8")))
    quality_weights: QualityWeights = field(default_factory=QualityWeights)
    compatibility_weights: CompatibilityWeights = field(default_factory=CompatibilityWeights)
    evidence_credit: EvidenceCredit = field(default_factory=EvidenceCredit)
    calibration: SimilarityCalibration = field(default_factory=SimilarityCalibration)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.gemini_api_key)


settings = Settings()
