import logging
import time
from dataclasses import asdict
from typing import Callable

from app.config import Settings, settings as default_settings
from app.llm.gemini_client import InsightGenerator
from app.llm.interview import template_questions
from app.ml.embeddings import Embedder, get_embedder
from app.ml.matching import MatchResult, match_resume_to_jd
from app.ml.role_classifier import RoleClassifier, get_role_classifier
from app.ml.skill_ner import SkillNER, get_skill_ner
from app.nlp.jd_parser import JobDescription, parse_job_description
from app.nlp.preprocessing import normalize_text, redact_pii, segment_units, word_count
from app.nlp.sections import EVIDENCE_SECTIONS, ResumeSections, split_sections
from app.nlp.skills import SkillProfile, SkillTaxonomy, build_skill_profile, get_taxonomy
from app.schemas import AnalysisResponse, LLMReport, ScoreComponent
from app.scoring.compatibility import CompatibilityReport, assess_compatibility
from app.scoring.quality import Component, QualityReport, assess_quality

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Scores are transparent heuristics built from the components shown, not an official ATS score or a hiring "
    "probability. Similarity values are cosine similarities between sentence embeddings, not calibrated probabilities. "
    "The role classifier was trained on synthetic data."
)
ROLE_NOTE = (
    "Probabilities come from a TF-IDF + logistic regression model trained on a synthetic corpus; treat them as "
    "relative evidence between roles, not calibrated likelihoods."
)


def _components(components: dict[str, Component]) -> list[ScoreComponent]:
    return [
        ScoreComponent(
            name=name,
            score=round(component.score * 100, 1),
            weight=component.weight,
            contribution=round(component.contribution * 100, 2),
            reasons=component.reasons,
        )
        for name, component in components.items()
    ]


class AnalysisService:
    def __init__(
        self,
        settings: Settings = default_settings,
        taxonomy: SkillTaxonomy | None = None,
        embedder_factory: Callable[[], Embedder] | None = None,
        role_classifier: RoleClassifier | None = None,
        insight_generator: InsightGenerator | None = None,
        skill_ner_factory: Callable[[], SkillNER | None] | None = None,
    ):
        self.settings = settings
        self.taxonomy = taxonomy or get_taxonomy()
        self._embedder_factory = embedder_factory or (lambda: get_embedder(settings.embedding_model))
        self._embedder: Embedder | None = None
        self._role_classifier = role_classifier
        self.insights = insight_generator or InsightGenerator(settings, self.taxonomy)
        self._skill_ner_factory = skill_ner_factory or (get_skill_ner if settings.use_skill_ner else (lambda: None))
        self._skill_ner: SkillNER | None = None
        self._skill_ner_checked = False

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = self._embedder_factory()
        return self._embedder

    @property
    def embedder_loaded(self) -> bool:
        return self._embedder is not None

    @property
    def role_classifier(self) -> RoleClassifier:
        if self._role_classifier is None:
            self._role_classifier = get_role_classifier(self.settings.role_classifier)
        return self._role_classifier

    @property
    def skill_ner(self) -> SkillNER | None:
        if not self._skill_ner_checked:
            self._skill_ner = self._skill_ner_factory()
            self._skill_ner_checked = True
        return self._skill_ner

    def warm_up(self) -> None:
        _ = self.embedder
        _ = self.role_classifier
        _ = self.skill_ner

    def discover_skills(self, sections: ResumeSections) -> list[dict]:
        ner = self.skill_ner
        if ner is None:
            return []
        units = [
            (unit, name)
            for name in ("skills", "experience", "projects", "publications", "achievements")
            for unit in segment_units(sections.get(name), min_words=1)
        ]
        if not units:
            return []
        discovered: dict[str, dict] = {}
        predictions = ner.predict([u for u, _ in units], min_confidence=self.settings.skill_ner_min_confidence)
        for (unit, section), spans in zip(units, predictions):
            mentions = self.taxonomy.find_mentions(unit, section)
            for span in spans:
                term = span.text.strip(" .,;:()")
                if len(term) < 2 or any(span.start < m.end and m.start < span.end for m in mentions):
                    continue
                if self.taxonomy.find_mentions(term, "unknown_list"):
                    continue
                key = term.lower()
                if key not in discovered or discovered[key]["confidence"] < span.confidence:
                    discovered[key] = {"term": term, "section": section, "confidence": span.confidence, "context": unit[:200]}
        return sorted(discovered.values(), key=lambda d: -d["confidence"])[:25]

    def analyze(self, resume_text: str, jd_text: str | None = None, use_llm: bool = True) -> AnalysisResponse:
        started = time.perf_counter()
        text = normalize_text(resume_text)
        sections = split_sections(text)
        profile = build_skill_profile(sections, self.taxonomy)
        quality = assess_quality(sections, profile, self.taxonomy, self.settings.quality_weights)

        classifier_text = sections.text_for(tuple(n for n in sections.order if n != "header")) or text
        role_result = self.role_classifier.predict(classifier_text)

        jd: JobDescription | None = None
        match: MatchResult | None = None
        compatibility: CompatibilityReport | None = None
        if jd_text and jd_text.strip():
            jd = parse_job_description(jd_text, self.taxonomy)
            match = match_resume_to_jd(sections, profile, jd, self.taxonomy, self.embedder, self.settings.calibration)
            compatibility = assess_compatibility(match, self.settings.compatibility_weights, self.settings.evidence_credit)

        templates = template_questions(profile, match)
        llm_report = self._llm_report(use_llm, sections, profile, quality, role_result, match, compatibility, jd)

        payload = {
            "meta": {
                "embedding_model": self.settings.embedding_model if match else "not used (no job description)",
                "role_model": role_result.model,
                "skill_ner_model": "distilbert-base-cased (fine-tuned)" if self.skill_ner else "disabled",
                "processing_ms": int((time.perf_counter() - started) * 1000),
                "disclaimer": DISCLAIMER,
            },
            "resume": {"sections_found": sections.found, "word_count": word_count(text), "character_count": len(text)},
            "skills": {**self._skills_payload(profile), "model_discovered": self.discover_skills(sections)},
            "quality": {
                "score": quality.score,
                "components": _components(quality.components),
                "weak_bullets": [asdict(b) for b in quality.bullets if b.score < 0.6][:8],
                "strong_bullets": [asdict(b) for b in reversed(quality.bullets) if b.score >= 0.85][:3],
                "projects": [asdict(p) for p in quality.projects],
                "missing_sections": quality.missing_sections,
                "bullet_count": len(quality.bullets),
            },
            "role": {
                "predictions": [asdict(p) for p in role_result.predictions],
                "model": role_result.model,
                "supporting_terms": role_result.supporting_terms,
                "note": ROLE_NOTE,
            },
            "job_match": self._job_match_payload(match, compatibility, jd),
            "interview_questions": [asdict(q) for q in templates],
            "llm": llm_report,
        }
        return AnalysisResponse.model_validate(payload)

    def _skills_payload(self, profile: SkillProfile) -> dict:
        by_category: dict[str, list[str]] = {}
        for evidence in profile.skills.values():
            by_category.setdefault(evidence.category, []).append(evidence.name)
        items = sorted(profile.skills.values(), key=lambda e: (e.level != "demonstrated", -e.mention_count, e.name))
        return {
            "items": [asdict(e) for e in items],
            "by_category": by_category,
            "excluded": profile.excluded[:10],
            "unrecognized_terms": profile.unrecognized_terms,
            "demonstrated_count": len(profile.demonstrated),
            "listed_only_count": len(profile.listed_only),
        }

    def _job_match_payload(self, match: MatchResult | None, compatibility: CompatibilityReport | None, jd: JobDescription | None) -> dict | None:
        if not (match and compatibility and jd):
            return None
        return {
            "score": compatibility.score,
            "band": compatibility.band,
            "components": _components(compatibility.components),
            "highlights": compatibility.highlights,
            "requirements": [asdict(r) for r in match.requirement_matches],
            "skills": [asdict(s) for s in match.skill_matches],
            "section_similarity": match.section_similarity,
            "document_similarity": match.document_similarity,
            "required_skill_count": len(jd.required_skills),
            "preferred_skill_count": len(jd.preferred_skills),
            "jd_unrecognized_terms": jd.unrecognized_terms,
        }

    def _llm_report(
        self,
        use_llm: bool,
        sections: ResumeSections,
        profile: SkillProfile,
        quality: QualityReport,
        role_result,
        match: MatchResult | None,
        compatibility: CompatibilityReport | None,
        jd: JobDescription | None,
    ) -> LLMReport:
        if not use_llm:
            return LLMReport(status="skipped", message="LLM insights were not requested.")
        weak_bullets = [b.text for b in quality.bullets if b.score < 0.6][:6]
        context = {
            "predicted_role": role_result.predictions[0].role,
            "resume_quality_score": quality.score,
            "quality_findings": {name: c.reasons for name, c in quality.components.items()},
            "weak_bullets": weak_bullets,
            "project_issues": {p.title: p.issues for p in quality.projects},
            "demonstrated_skills": profile.demonstrated,
            "listed_but_not_demonstrated": profile.listed_only,
            "resume_excerpt": redact_pii(sections.text_for(EVIDENCE_SECTIONS))[:3500],
        }
        jd_skills: set[str] = set()
        if match and compatibility and jd:
            jd_skills = set(jd.required_skills) | set(jd.preferred_skills)
            context.update(
                {
                    "job_compatibility_score": compatibility.score,
                    "missing_job_skills": [m.skill for m in match.skill_matches if m.status == "missing"],
                    "related_skill_substitutes": {m.skill: m.related_to for m in match.skill_matches if m.status == "related"},
                    "weakly_covered_requirements": [r.requirement for r in match.requirement_matches if r.status == "weak"][:6],
                    "job_description_excerpt": redact_pii(jd.text)[:2500],
                }
            )
        outcome = self.insights.generate(context, set(profile.skills), jd_skills, weak_bullets)
        report = LLMReport(status=outcome.status, message=outcome.message, model=outcome.model, removed_by_guardrails=outcome.removed)
        if outcome.insights:
            report = report.model_copy(update=outcome.insights.model_dump())
            report = LLMReport.model_validate(report.model_dump())
        return report
