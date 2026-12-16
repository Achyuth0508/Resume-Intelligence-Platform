import re
from dataclasses import dataclass, field

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "career summary", "objective", "career objective", "profile", "about me", "about"),
    "education": ("education", "academic background", "academic details", "academics", "qualifications", "educational qualifications", "academic qualifications"),
    "experience": ("experience", "work experience", "professional experience", "internships", "internship", "internship experience", "employment", "employment history", "work history", "industry experience"),
    "projects": ("projects", "personal projects", "academic projects", "key projects", "notable projects", "selected projects", "project work", "technical projects", "major projects"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack", "skills and tools", "tools and technologies", "technical expertise", "skills summary", "key skills", "relevant skills"),
    "achievements": ("achievements", "awards", "honors", "honours", "accomplishments", "awards and achievements", "achievements and awards", "scholastic achievements"),
    "certifications": ("certifications", "certificates", "courses", "online courses", "licenses and certifications", "certifications and courses"),
    "publications": ("publications", "research", "research experience", "papers", "research publications"),
    "coursework": ("relevant coursework", "coursework", "key courses"),
    "activities": ("extracurricular", "extracurricular activities", "activities", "positions of responsibility", "leadership", "volunteering", "hobbies", "interests"),
}

EVIDENCE_SECTIONS = ("experience", "projects", "publications", "achievements")
LISTING_SECTIONS = ("skills", "summary", "certifications", "coursework")
CORE_SECTIONS = ("education", "skills", "projects", "experience")

_ALIAS_LOOKUP = {alias: name for name, aliases in SECTION_ALIASES.items() for alias in aliases}
_HEADER_CLEAN = re.compile(r"[^a-z& ]+")


@dataclass
class ResumeSections:
    sections: dict[str, str] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def get(self, name: str, default: str = "") -> str:
        return self.sections.get(name, default)

    def text_for(self, names: tuple[str, ...]) -> str:
        return "\n".join(self.sections[n] for n in names if self.sections.get(n))

    @property
    def found(self) -> list[str]:
        return [name for name in self.order if name != "header" and self.sections.get(name, "").strip()]


def _normalize_header(text: str) -> str:
    cleaned = _HEADER_CLEAN.sub(" ", text.lower().replace("&", " and "))
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_header(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return None
    head, sep, rest = stripped.partition(":")
    candidate = _normalize_header(head)
    if candidate in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[candidate], rest.strip() if sep else ""
    return None


def split_sections(text: str) -> ResumeSections:
    buckets: dict[str, list[str]] = {"header": []}
    order = ["header"]
    current = "header"
    for line in text.split("\n"):
        detected = detect_header(line)
        if detected:
            current, remainder = detected
            if current not in buckets:
                buckets[current] = []
                order.append(current)
            if remainder:
                buckets[current].append(remainder)
            continue
        buckets[current].append(line)
    sections = {name: "\n".join(lines).strip() for name, lines in buckets.items()}
    return ResumeSections(sections=sections, order=order)
