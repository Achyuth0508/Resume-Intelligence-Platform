from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from app.config import SimilarityCalibration
from app.ml.embeddings import Embedder, cosine_matrix, mean_pool
from app.nlp.jd_parser import JobDescription
from app.nlp.preprocessing import segment_units
from app.nlp.sections import ResumeSections
from app.nlp.skills import SkillProfile, SkillTaxonomy

MATCHABLE_SECTIONS = ("summary", "experience", "projects", "skills", "publications", "achievements", "certifications", "coursework", "education")
REQUIREMENT_EVIDENCE_SECTIONS = ("summary", "experience", "projects", "publications", "achievements", "certifications")

SkillStatus = Literal["demonstrated", "listed", "related", "missing"]


@dataclass
class ResumeChunk:
    text: str
    section: str


@dataclass
class RequirementMatch:
    requirement: str
    priority: str
    skills: list[str]
    similarity: float
    coverage: float
    status: Literal["strong", "partial", "weak"]
    evidence: str
    evidence_section: str


@dataclass
class SkillMatch:
    skill: str
    priority: str
    status: SkillStatus
    category: str
    jd_mentions: int
    related_to: str | None = None
    evidence: list[str] = field(default_factory=list)
    learning_priority: str | None = None


@dataclass
class MatchResult:
    requirement_matches: list[RequirementMatch]
    skill_matches: list[SkillMatch]
    section_similarity: dict[str, float]
    document_similarity: float
    requirement_coverage: float
    chunk_count: int


def calibrate(similarity: float, calibration: SimilarityCalibration) -> float:
    span = calibration.ceiling - calibration.floor
    return float(np.clip((similarity - calibration.floor) / span, 0.0, 1.0))


def build_resume_chunks(sections: ResumeSections) -> list[ResumeChunk]:
    chunks: list[ResumeChunk] = []
    seen: set[str] = set()
    for name in sections.order:
        if name not in MATCHABLE_SECTIONS:
            continue
        min_words = 1 if name == "skills" else 4
        for unit in segment_units(sections.get(name), min_words=min_words):
            key = unit.lower()
            if key not in seen:
                seen.add(key)
                chunks.append(ResumeChunk(unit[:500], name))
    return chunks


def _requirement_status(similarity: float, calibration: SimilarityCalibration) -> Literal["strong", "partial", "weak"]:
    if similarity >= calibration.match_threshold:
        return "strong"
    if similarity >= (calibration.floor + calibration.match_threshold) / 2:
        return "partial"
    return "weak"


def match_requirements(
    jd: JobDescription,
    chunks: list[ResumeChunk],
    chunk_vectors: np.ndarray,
    embedder: Embedder,
    calibration: SimilarityCalibration,
) -> list[RequirementMatch]:
    if not jd.requirements or not chunks:
        return []
    requirement_vectors = embedder.encode([r.text for r in jd.requirements])
    similarities = cosine_matrix(requirement_vectors, chunk_vectors)
    matches = []
    for index, requirement in enumerate(jd.requirements):
        best = int(np.argmax(similarities[index]))
        score = float(similarities[index, best])
        matches.append(
            RequirementMatch(
                requirement=requirement.text,
                priority=requirement.priority,
                skills=requirement.skills,
                similarity=round(score, 4),
                coverage=round(calibrate(score, calibration), 4),
                status=_requirement_status(score, calibration),
                evidence=chunks[best].text,
                evidence_section=chunks[best].section,
            )
        )
    return matches


def _learning_priority(priority: str, status: SkillStatus) -> str | None:
    if status in ("demonstrated", "listed"):
        return None
    if priority == "required":
        return "high" if status == "missing" else "medium"
    return "medium" if status == "missing" else "low"


def match_skills(jd: JobDescription, profile: SkillProfile, taxonomy: SkillTaxonomy) -> list[SkillMatch]:
    jd_skills = [(s, "required") for s in jd.required_skills] + [(s, "preferred") for s in jd.preferred_skills]
    resume_skills = list(profile.skills)
    related: dict[str, str] = {}
    for skill, _ in jd_skills:
        if skill in profile.skills:
            continue
        substitutes = taxonomy.related_skills(skill, resume_skills)
        if substitutes:
            substitutes.sort(key=lambda s: (profile.skills[s].level != "demonstrated", -profile.skills[s].mention_count))
            related[skill] = substitutes[0]

    results = []
    for skill, priority in jd_skills:
        evidence = profile.skills.get(skill)
        if evidence:
            status: SkillStatus = evidence.level
        elif skill in related:
            status = "related"
        else:
            status = "missing"
        results.append(
            SkillMatch(
                skill=skill,
                priority=priority,
                status=status,
                category=taxonomy.category_of(skill),
                jd_mentions=jd.skill_mentions.get(skill, 0),
                related_to=related.get(skill),
                evidence=evidence.evidence[:2] if evidence else [],
                learning_priority=_learning_priority(priority, status),
            )
        )
    order = {"high": 0, "medium": 1, "low": 2, None: 3}
    results.sort(key=lambda m: (order[m.learning_priority], m.priority != "required", -m.jd_mentions))
    return results


def section_similarities(chunks: list[ResumeChunk], chunk_vectors: np.ndarray, jd_vector: np.ndarray) -> dict[str, float]:
    by_section: dict[str, list[int]] = {}
    for index, chunk in enumerate(chunks):
        by_section.setdefault(chunk.section, []).append(index)
    return {
        section: round(float(mean_pool(chunk_vectors[indices]) @ jd_vector), 4)
        for section, indices in by_section.items()
    }


def match_resume_to_jd(
    sections: ResumeSections,
    profile: SkillProfile,
    jd: JobDescription,
    taxonomy: SkillTaxonomy,
    embedder: Embedder,
    calibration: SimilarityCalibration,
) -> MatchResult:
    chunks = build_resume_chunks(sections)
    chunk_vectors = embedder.encode([c.text for c in chunks]) if chunks else np.zeros((0, 1))
    requirement_texts = [r.text for r in jd.requirements] or [jd.text[:2000]]
    jd_vector = mean_pool(embedder.encode(requirement_texts))

    evidence_index = [i for i, c in enumerate(chunks) if c.section in REQUIREMENT_EVIDENCE_SECTIONS]
    evidence_chunks = [chunks[i] for i in evidence_index]
    requirement_matches = match_requirements(jd, evidence_chunks, chunk_vectors[evidence_index], embedder, calibration)
    skill_matches = match_skills(jd, profile, taxonomy)
    sections_sim = section_similarities(chunks, chunk_vectors, jd_vector) if chunks else {}
    document_similarity = float(mean_pool(chunk_vectors) @ jd_vector) if chunks else 0.0

    if requirement_matches:
        weights = np.array([1.0 if m.priority == "required" else 0.5 for m in requirement_matches])
        coverage = float(np.average([m.coverage for m in requirement_matches], weights=weights))
    else:
        coverage = 0.0

    return MatchResult(
        requirement_matches=requirement_matches,
        skill_matches=skill_matches,
        section_similarity=sections_sim,
        document_similarity=round(document_similarity, 4),
        requirement_coverage=round(coverage, 4),
        chunk_count=len(chunks),
    )
