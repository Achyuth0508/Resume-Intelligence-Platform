from typing import Literal

from pydantic import BaseModel

from app.llm.schemas import BulletRewrite, CompetencyGap, InterviewQuestion, Recommendation


class ScoreComponent(BaseModel):
    name: str
    score: float
    weight: float
    contribution: float
    reasons: list[str]


class SkillItem(BaseModel):
    name: str
    category: str
    level: Literal["demonstrated", "listed"]
    sections: list[str]
    mention_count: int
    evidence: list[str]
    inferred_from: str | None = None


class ExcludedSkill(BaseModel):
    skill: str
    reason: str
    context: str


class DiscoveredSkill(BaseModel):
    term: str
    section: str
    confidence: float
    context: str


class SkillsReport(BaseModel):
    items: list[SkillItem]
    by_category: dict[str, list[str]]
    excluded: list[ExcludedSkill]
    unrecognized_terms: list[str]
    demonstrated_count: int
    listed_only_count: int
    model_discovered: list[DiscoveredSkill] = []


class BulletReport(BaseModel):
    text: str
    section: str
    score: float
    issues: list[str]


class ProjectReport(BaseModel):
    title: str
    score: float
    skills: list[str]
    signals: dict[str, bool]
    issues: list[str]


class QualityReportModel(BaseModel):
    score: float
    components: list[ScoreComponent]
    weak_bullets: list[BulletReport]
    strong_bullets: list[BulletReport]
    projects: list[ProjectReport]
    missing_sections: list[str]
    bullet_count: int


class RolePredictionModel(BaseModel):
    role: str
    probability: float


class RoleReport(BaseModel):
    predictions: list[RolePredictionModel]
    model: str
    supporting_terms: list[str]
    note: str


class RequirementMatchModel(BaseModel):
    requirement: str
    priority: str
    skills: list[str]
    similarity: float
    coverage: float
    status: Literal["strong", "partial", "weak"]
    evidence: str
    evidence_section: str


class SkillMatchModel(BaseModel):
    skill: str
    priority: str
    status: Literal["demonstrated", "listed", "related", "missing"]
    category: str
    jd_mentions: int
    related_to: str | None
    evidence: list[str]
    learning_priority: str | None


class JobMatchReport(BaseModel):
    score: float
    band: str
    components: list[ScoreComponent]
    highlights: list[str]
    requirements: list[RequirementMatchModel]
    skills: list[SkillMatchModel]
    section_similarity: dict[str, float]
    document_similarity: float
    required_skill_count: int
    preferred_skill_count: int
    jd_unrecognized_terms: list[str]


class InterviewQuestionModel(BaseModel):
    question: str
    topic: str
    based_on: str
    difficulty: str
    source: Literal["template", "llm"]


class LLMReport(BaseModel):
    status: Literal["ok", "disabled", "error", "skipped"]
    message: str | None = None
    model: str | None = None
    summary: str | None = None
    recommendations: list[Recommendation] = []
    bullet_rewrites: list[BulletRewrite] = []
    competency_gaps: list[CompetencyGap] = []
    interview_questions: list[InterviewQuestion] = []
    removed_by_guardrails: list[str] = []


class ResumeOverview(BaseModel):
    sections_found: list[str]
    word_count: int
    character_count: int


class AnalysisMeta(BaseModel):
    embedding_model: str
    role_model: str
    skill_ner_model: str = "disabled"
    processing_ms: int
    disclaimer: str


class AnalysisResponse(BaseModel):
    meta: AnalysisMeta
    resume: ResumeOverview
    skills: SkillsReport
    quality: QualityReportModel
    role: RoleReport
    job_match: JobMatchReport | None
    interview_questions: list[InterviewQuestionModel]
    llm: LLMReport


class HealthResponse(BaseModel):
    status: str
    version: str
    embedding_model: str
    embedding_model_loaded: bool
    role_model: str
    llm_configured: bool
    taxonomy_size: int
