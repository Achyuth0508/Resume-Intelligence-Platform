from typing import Literal

from pydantic import BaseModel, Field


class Recommendation(BaseModel):
    title: str
    detail: str
    grounded_in: str = Field(description="The analysis finding or resume text this recommendation is based on.")
    priority: Literal["high", "medium", "low"]


class BulletRewrite(BaseModel):
    original: str = Field(description="A bullet copied verbatim from the resume.")
    suggestion: str = Field(description="Improved bullet. Unknown numbers must be bracketed placeholders such as [X%].")
    rationale: str


class CompetencyGap(BaseModel):
    skill: str
    why_it_matters: str
    how_to_demonstrate: str


class InterviewQuestion(BaseModel):
    question: str
    topic: str
    based_on: str = Field(description="The resume statement or JD requirement the question is derived from.")
    difficulty: Literal["foundational", "intermediate", "advanced"]


class LLMInsights(BaseModel):
    summary: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    bullet_rewrites: list[BulletRewrite] = Field(default_factory=list)
    competency_gaps: list[CompetencyGap] = Field(default_factory=list)
    interview_questions: list[InterviewQuestion] = Field(default_factory=list)
