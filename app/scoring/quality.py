import re
from dataclasses import dataclass, field

from app.config import QualityWeights
from app.nlp.preprocessing import EMAIL, is_bullet_line, logical_lines, looks_like_entry_header, strip_bullet, word_count
from app.nlp.sections import ResumeSections
from app.nlp.skills import SkillProfile, SkillTaxonomy

ACTION_VERBS = {
    "achieved", "analyzed", "architected", "automated", "benchmarked", "built", "created", "debugged", "delivered",
    "deployed", "designed", "developed", "engineered", "evaluated", "experimented", "extracted", "fine-tuned",
    "implemented", "improved", "increased", "integrated", "launched", "led", "migrated", "modeled", "optimized",
    "orchestrated", "parallelized", "processed", "profiled", "published", "reduced", "refactored", "researched",
    "scaled", "shipped", "streamlined", "trained", "transformed", "visualized", "wrote", "accelerated", "authored",
    "constructed", "containerized", "cut", "established", "formulated", "identified", "instrumented", "mentored",
    "modernized", "predicted", "prototyped", "quantized", "redesigned", "resolved", "simplified", "spearheaded",
    "tuned", "validated", "classified", "clustered", "curated", "collected", "annotated", "indexed", "served",
    "leveraged", "secured", "championed", "drove", "enhanced", "applied", "conducted", "boosted", "generated",
    "coordinated", "organized", "presented", "won", "ranked", "awarded", "introduced", "managed", "programmed",
}
LABEL_PREFIX = re.compile(r"^([A-Z][^:.!?]{1,70}?):\s+(?=\S)")
WEAK_PHRASES = re.compile(
    r"^(?:worked on|working on|helped|assisted|responsible for|was responsible|was involved|involved in|"
    r"participated in|contributed to|tasked with|duties included|did|handled|made)\b",
    re.IGNORECASE,
)
METRIC = re.compile(
    r"(?<![A-Za-z])(?:\d+(?:\.\d+)?\s?(?:%|x\b|×|ms\b|sec\b|seconds\b|s\b|k\b|m\b|gb\b|mb\b|tb\b|hours?\b|days?\b)|"
    r"\d[\d,]*\+?\s?(?:users|requests|records|rows|documents|images|samples|queries|customers|downloads|stars|"
    r"members|participants|teams|endpoints|tests|models|features|classes|languages)\b|"
    r"(?:accuracy|f1|precision|recall|auc|bleu|rouge|map|latency|throughput)[^.]{0,20}?\d)",
    re.IGNORECASE,
)
DEPTH_EVIDENCE = re.compile(
    r"\b(?:deployed|deployment|hosted|live|production|api|endpoint|docker|evaluat\w*|accuracy|f1|precision|recall|"
    r"benchmark\w*|latency|users|tested|tests|github|open[\s-]source|ablation|baseline|validation|cross-validation)\b",
    re.IGNORECASE,
)


@dataclass
class BulletAssessment:
    text: str
    section: str
    score: float
    issues: list[str]


@dataclass
class ProjectAssessment:
    title: str
    score: float
    skills: list[str]
    signals: dict[str, bool]
    issues: list[str]


@dataclass
class Component:
    score: float
    weight: float
    reasons: list[str] = field(default_factory=list)

    @property
    def contribution(self) -> float:
        return self.score * self.weight


@dataclass
class QualityReport:
    score: float
    components: dict[str, Component]
    bullets: list[BulletAssessment]
    projects: list[ProjectAssessment]
    missing_sections: list[str]
    word_count: int


def strip_label(text: str) -> str:
    match = LABEL_PREFIX.match(text)
    if match and len(match.group(1).split()) <= 8:
        return text[match.end():]
    return text


def assess_bullet(text: str, section: str, taxonomy: SkillTaxonomy) -> BulletAssessment:
    words = strip_label(text).split()
    first = words[0].lower().strip(",.:;") if words else ""
    issues = []
    score = 0.0
    if first in ACTION_VERBS:
        score += 0.35
    else:
        issues.append("does not open with a strong action verb")
    if METRIC.search(text):
        score += 0.35
    else:
        issues.append("no quantified result or metric")
    if taxonomy.extract(text, section=section):
        score += 0.15
    else:
        issues.append("no specific technology or method named")
    if 8 <= len(words) <= 40:
        score += 0.15
    elif len(words) < 8:
        issues.append("too short to explain what was done and why")
    else:
        issues.append("too long; split into focused bullets")
    if WEAK_PHRASES.match(strip_label(text)):
        score = max(0.0, score - 0.25)
        issues.insert(0, "uses passive or vague phrasing")
    return BulletAssessment(text=text[:300], section=section, score=round(score, 3), issues=issues)


def collect_bullets(sections: ResumeSections) -> list[tuple[str, str]]:
    bullets = []
    for name in ("experience", "projects", "publications", "achievements"):
        for unit, is_bullet in logical_lines(sections.get(name).split("\n")):
            if looks_like_entry_header(unit) or word_count(unit) < 5:
                continue
            if is_bullet or word_count(unit) >= 10:
                bullets.append((unit, name))
    return bullets


def split_projects(projects_text: str) -> list[tuple[str, list[str]]]:
    projects: list[tuple[str, list[str]]] = []
    for raw in projects_text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if is_bullet_line(line):
            content = strip_bullet(line)
            label = LABEL_PREFIX.match(content)
            if label and len(label.group(1).split()) <= 8 and (not projects or projects[-1][1]):
                projects.append((label.group(1).strip(), [content[label.end():]]))
                continue
            if not projects:
                projects.append(("Untitled project", []))
            projects[-1][1].append(content)
        elif projects and projects[-1][1] and (line[0].islower() or not projects[-1][1][-1].rstrip().endswith(".")) and len(line.split()) > 6:
            projects[-1][1][-1] = f"{projects[-1][1][-1]} {line}"
        elif len(line.split()) <= 14 and not line.endswith("."):
            projects.append((line, []))
        elif projects:
            projects[-1][1].append(line)
        else:
            projects.append(("Untitled project", [line]))
    return [(title, body) for title, body in projects if body or len(title.split()) > 6]


def assess_project(title: str, body: list[str], taxonomy: SkillTaxonomy) -> ProjectAssessment:
    text = " ".join([title, *body])
    skills = taxonomy.extract(text, section="projects")
    signals = {
        "names_technologies": len(skills) >= 2,
        "quantified_outcome": bool(METRIC.search(text)),
        "evaluation_or_deployment": bool(DEPTH_EVIDENCE.search(text)),
        "explains_implementation": any(w.lower().strip(",.") in ACTION_VERBS for w in text.split()),
        "sufficient_detail": word_count(text) >= 25,
    }
    messages = {
        "names_technologies": "name the specific tools, models or libraries used",
        "quantified_outcome": "add a measurable result (accuracy, latency, users, dataset size)",
        "evaluation_or_deployment": "show how it was evaluated, tested or deployed",
        "explains_implementation": "describe what you built using action verbs",
        "sufficient_detail": "add one or two lines on the problem and approach",
    }
    issues = [messages[k] for k, ok in signals.items() if not ok]
    score = sum(signals.values()) / len(signals)
    return ProjectAssessment(title=title[:120], score=round(score, 3), skills=skills, signals=signals, issues=issues)


def _structure_component(sections: ResumeSections, words: int, bullet_count: int, weight: float) -> tuple[Component, list[str]]:
    found = set(sections.found)
    has_evidence_section = bool(found & {"projects", "experience"})
    checks = {
        "education section present": "education" in found,
        "skills section present": "skills" in found,
        "projects or experience section present": has_evidence_section,
        "contact email present": bool(EMAIL.search(sections.get("header")) or EMAIL.search(sections.text_for(tuple(sections.order)))),
        "length between 300 and 1000 words": 300 <= words <= 1000,
        "achievements written as bullet points (5+)": bullet_count >= 5,
    }
    reasons = [f"{'✓' if ok else '✗'} {label}" for label, ok in checks.items()]
    missing = [s for s in ("education", "skills") if s not in found]
    if not has_evidence_section:
        missing.append("projects or experience")
    return Component(sum(checks.values()) / len(checks), weight, reasons), missing


def _skill_evidence_component(profile: SkillProfile, weight: float) -> Component:
    total = len(profile.skills)
    demonstrated = profile.demonstrated
    if total == 0:
        return Component(0.0, weight, ["No recognised technical skills were found."])
    ratio = len(demonstrated) / total
    coverage_penalty = min(1.0, total / 6)
    reasons = [f"{len(demonstrated)} of {total} skills are backed by project or experience evidence."]
    listed = profile.listed_only
    if listed:
        reasons.append("Listed without supporting evidence: " + ", ".join(listed[:10]))
    if total < 6:
        reasons.append("Fewer than 6 recognised technical skills; the score is scaled down accordingly.")
    return Component(ratio * coverage_penalty, weight, reasons)


def assess_quality(sections: ResumeSections, profile: SkillProfile, taxonomy: SkillTaxonomy, weights: QualityWeights) -> QualityReport:
    full_text = sections.text_for(tuple(sections.order))
    words = word_count(full_text)
    raw_bullets = collect_bullets(sections)
    bullets = [assess_bullet(text, section, taxonomy) for text, section in raw_bullets]
    projects = [assess_project(t, b, taxonomy) for t, b in split_projects(sections.get("projects"))]

    structure, missing_sections = _structure_component(sections, words, len(bullets), weights.structure)

    if bullets:
        bullet_score = sum(b.score for b in bullets) / len(bullets)
        with_metrics = sum(1 for b in bullets if "no quantified result or metric" not in b.issues)
        weak = sum(1 for b in bullets if b.issues and b.issues[0] == "uses passive or vague phrasing")
        bullet_reasons = [
            f"{with_metrics} of {len(bullets)} bullets contain a quantified result.",
            f"{weak} bullets use vague phrasing such as 'worked on' or 'responsible for'.",
        ]
    else:
        bullet_score = 0.0
        bullet_reasons = ["No experience or project bullets were detected."]
    bullet_component = Component(bullet_score, weights.bullet_impact, bullet_reasons)

    skill_component = _skill_evidence_component(profile, weights.skill_evidence)

    if projects:
        top = sorted(projects, key=lambda p: p.score, reverse=True)[:4]
        project_score = sum(p.score for p in top) / len(top)
        project_reasons = [f"{p.title}: {round(p.score * 5)}/5 depth signals" for p in top]
    elif sections.get("experience"):
        experience_units = [b for b in bullets if b.section == "experience"]
        project_score = 0.5 * (sum(b.score for b in experience_units) / len(experience_units)) if experience_units else 0.0
        project_reasons = ["No projects section; depth estimated at half weight from experience bullets."]
    else:
        project_score = 0.0
        project_reasons = ["No projects section was found."]
    project_component = Component(project_score, weights.project_depth, project_reasons)

    components = {
        "structure": structure,
        "bullet_impact": bullet_component,
        "skill_evidence": skill_component,
        "project_depth": project_component,
    }
    total_weight = sum(c.weight for c in components.values())
    score = 100 * sum(c.contribution for c in components.values()) / total_weight
    return QualityReport(
        score=round(score, 1),
        components=components,
        bullets=sorted(bullets, key=lambda b: b.score),
        projects=projects,
        missing_sections=missing_sections,
        word_count=words,
    )

