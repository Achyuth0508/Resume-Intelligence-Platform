from dataclasses import dataclass, field

from app.config import CompatibilityWeights, EvidenceCredit
from app.ml.matching import MatchResult, SkillMatch
from app.scoring.quality import Component


@dataclass
class CompatibilityReport:
    score: float
    band: str
    components: dict[str, Component]
    highlights: list[str] = field(default_factory=list)


def _credit(match: SkillMatch, credit: EvidenceCredit) -> float:
    return getattr(credit, match.status)


def _skill_component(matches: list[SkillMatch], weight: float, credit: EvidenceCredit, label: str) -> Component | None:
    if not matches:
        return None
    score = sum(_credit(m, credit) for m in matches) / len(matches)
    counts = {status: sum(1 for m in matches if m.status == status) for status in ("demonstrated", "listed", "related", "missing")}
    reasons = [
        f"{counts['demonstrated']} demonstrated, {counts['listed']} listed only, "
        f"{counts['related']} covered by a related skill, {counts['missing']} missing (of {len(matches)} {label} skills)."
    ]
    missing = [m.skill for m in matches if m.status == "missing"]
    if missing:
        reasons.append("Missing: " + ", ".join(missing[:8]))
    related = [f"{m.skill} (via {m.related_to})" for m in matches if m.status == "related"]
    if related:
        reasons.append("Partially covered: " + ", ".join(related[:6]))
    return Component(score, weight, reasons)


def band_for(score: float) -> str:
    if score >= 70:
        return "Strong alignment"
    if score >= 50:
        return "Moderate alignment"
    if score >= 30:
        return "Limited alignment"
    return "Low alignment"


def assess_compatibility(match: MatchResult, weights: CompatibilityWeights, credit: EvidenceCredit) -> CompatibilityReport:
    required = [m for m in match.skill_matches if m.priority == "required"]
    preferred = [m for m in match.skill_matches if m.priority == "preferred"]
    components: dict[str, Component] = {}

    required_component = _skill_component(required, weights.required_skills, credit, "required")
    if required_component:
        components["required_skills"] = required_component
    preferred_component = _skill_component(preferred, weights.preferred_skills, credit, "preferred")
    if preferred_component:
        components["preferred_skills"] = preferred_component

    if match.requirement_matches:
        strong = sum(1 for r in match.requirement_matches if r.status == "strong")
        partial = sum(1 for r in match.requirement_matches if r.status == "partial")
        components["requirement_coverage"] = Component(
            match.requirement_coverage,
            weights.requirement_coverage,
            [
                f"{strong} of {len(match.requirement_matches)} JD requirements have a strongly similar resume statement; {partial} partially.",
                f"Coverage is the weighted mean of calibrated best-match cosine similarities (document-level cosine: {match.document_similarity:.2f}).",
            ],
        )

    if not components:
        return CompatibilityReport(0.0, "Insufficient job description detail", {}, ["No skills or requirements could be extracted from the job description."])

    total_weight = sum(c.weight for c in components.values())
    score = round(100 * sum(c.contribution for c in components.values()) / total_weight, 1)

    highlights = []
    best = sorted((r for r in match.requirement_matches if r.status == "strong"), key=lambda r: r.similarity, reverse=True)[:2]
    for requirement in best:
        highlights.append(f"“{requirement.requirement[:90]}” ↔ {requirement.evidence_section}: “{requirement.evidence[:90]}” (cos {requirement.similarity:.2f})")
    gaps = [m.skill for m in required if m.status == "missing"][:4]
    if gaps:
        highlights.append("Largest required-skill gaps: " + ", ".join(gaps))
    return CompatibilityReport(score=score, band=band_for(score), components=components, highlights=highlights)
