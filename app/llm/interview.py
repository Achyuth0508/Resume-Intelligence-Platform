from dataclasses import dataclass

from app.ml.matching import MatchResult
from app.nlp.skills import SkillProfile

CATEGORY_PROBES = {
    "ml": "How did you split the data and guard against leakage, and which metric did you optimise for {skill}? Why that metric?",
    "deep_learning": "Which architecture and loss did you use with {skill}, and how did you diagnose over- or under-fitting?",
    "nlp": "How did you handle tokenisation, class imbalance and evaluation in the {skill} work, and what were the main error types?",
    "genai": "How did you evaluate the {skill} component for correctness and hallucination, and what failure cases did you see?",
    "cv": "How did you prepare and augment the image data for {skill}, and how did you measure performance?",
    "data": "How did you validate data quality when using {skill}, and how did you communicate the result?",
    "databases": "How did you model the schema and choose indexes in {skill}? What query was slowest and why?",
    "cloud_devops": "How was {skill} configured in this project, and what would change to make it production-ready?",
    "mlops": "How did {skill} fit into your training-to-deployment workflow, and what did you monitor?",
    "web": "How would the {skill} part of this project behave under 10x traffic, and what would you change first?",
    "languages": "Why was {skill} the right language here, and which of its features mattered most for this work?",
    "cs_fundamentals": "Explain the {skill} decisions in this project and their time and space trade-offs.",
}
DEFAULT_PROBE = "Walk through how you used {skill} here: what alternatives did you consider and how did you measure success?"


@dataclass
class TemplateQuestion:
    question: str
    topic: str
    based_on: str
    difficulty: str
    source: str = "template"


def template_questions(profile: SkillProfile, match: MatchResult | None, limit: int = 8) -> list[TemplateQuestion]:
    questions: list[TemplateQuestion] = []
    used_evidence: set[str] = set()
    demonstrated = sorted(
        (e for e in profile.skills.values() if e.level == "demonstrated" and e.evidence),
        key=lambda e: -e.mention_count,
    )
    if match:
        jd_skills = {m.skill for m in match.skill_matches}
        demonstrated.sort(key=lambda e: e.name not in jd_skills)

    for evidence in demonstrated:
        statement = next((u for u in evidence.evidence if u not in used_evidence), None)
        if statement is None:
            continue
        used_evidence.add(statement)
        probe = CATEGORY_PROBES.get(evidence.category, DEFAULT_PROBE).format(skill=evidence.name)
        questions.append(TemplateQuestion(probe, evidence.name, statement, "intermediate"))
        if len(questions) >= limit - 2:
            break

    for evidence in profile.skills.values():
        if len(questions) >= limit - 2:
            break
        if evidence.level == "listed":
            questions.append(
                TemplateQuestion(
                    f"You list {evidence.name} but no project shows it. Describe a concrete problem you solved with {evidence.name}.",
                    evidence.name,
                    f"{evidence.name} appears only in: {', '.join(evidence.sections)}",
                    "foundational",
                )
            )

    if match:
        for skill_match in match.skill_matches:
            if len(questions) >= limit:
                break
            if skill_match.priority != "required" or skill_match.status not in ("missing", "related"):
                continue
            if skill_match.status == "related":
                text = f"The role requires {skill_match.skill}; you have used {skill_match.related_to}. Compare the two and explain how you would transfer your experience."
            else:
                text = f"The role requires {skill_match.skill}. What do you know about it, and how would you get productive with it in your first month?"
            questions.append(TemplateQuestion(text, skill_match.skill, f"Job requirement: {skill_match.skill}", "foundational"))
    return questions[:limit]
