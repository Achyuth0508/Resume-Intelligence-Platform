import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

from app.config import TAXONOMY_PATH
from app.nlp.preprocessing import looks_like_entry_header, segment_units
from app.nlp.sections import EVIDENCE_SECTIONS, ResumeSections

ExtractionMode = Literal["naive", "dictionary", "contextual"]

NEGATION_CUES = re.compile(
    r"\b(?:no|not|never|lack(?:ing)?|without)\s+(?:any\s+)?(?:prior\s+|hands-on\s+|professional\s+|practical\s+)?"
    r"(?:experience|exposure|knowledge|familiarity|familiar|used|worked|background)\b"
    r"(?:\s+(?:with|in|of|on|using))?[^.;:]{0,30}$",
    re.IGNORECASE,
)
ASPIRATION_CUES = re.compile(
    r"\b(?:currently\s+learning|now\s+learning|am\s+learning|started\s+learning|learning\s+to\s+use|"
    r"plan(?:ning)?\s+to\s+learn|want\s+to\s+learn|interested\s+in\s+learning|aspiring\s+to\s+learn)\b[^.;:]{0,30}$",
    re.IGNORECASE,
)
LIST_LABEL = re.compile(r"^[A-Za-z /&()-]{2,40}:\s*")
TERM_SPLIT = re.compile(r"\s*(?:,|;|\||/|•|\band\b|\bor\b)\s*")
JD_REQUIREMENT_PHRASE = re.compile(
    r"(?:experience (?:with|in|using)|proficiency (?:in|with)|knowledge of|familiarity with|expertise in|"
    r"hands-on with|skilled in|working knowledge of|understanding of)\s+([^.;:\n]+)",
    re.IGNORECASE,
)
STOP_TERMS = {
    "etc", "others", "basics", "basic", "advanced", "intermediate", "tools", "languages", "frameworks",
    "libraries", "technologies", "concepts", "skills", "familiar", "good", "strong", "excellent", "the", "a", "an",
    "related", "similar", "modern", "fundamentals", "experience", "knowledge", "proficiency", "best practices",
}


@dataclass(frozen=True)
class SkillEntry:
    name: str
    category: str
    aliases: tuple[str, ...]
    case_sensitive: bool = False
    case_sensitive_aliases: bool = False
    skills_section_only: bool = False
    group: str | None = None
    implies: tuple[str, ...] = ()


@dataclass
class SkillMention:
    skill: str
    surface: str
    section: str
    unit: str
    start: int
    end: int
    status: Literal["affirmed", "negated", "aspirational"] = "affirmed"


@dataclass
class SkillEvidence:
    name: str
    category: str
    level: Literal["demonstrated", "listed"]
    sections: list[str]
    mention_count: int
    evidence: list[str] = field(default_factory=list)
    inferred_from: str | None = None


@dataclass
class SkillProfile:
    skills: dict[str, SkillEvidence]
    excluded: list[dict]
    unrecognized_terms: list[str]

    @property
    def demonstrated(self) -> list[str]:
        return [s for s, e in self.skills.items() if e.level == "demonstrated"]

    @property
    def listed_only(self) -> list[str]:
        return [s for s, e in self.skills.items() if e.level == "listed"]


def _surface_pattern(surface: str) -> str:
    tokens = re.split(r"(\s+|-)", surface)
    parts = []
    for token in tokens:
        if not token:
            continue
        if token.isspace():
            parts.append(r"[\s\-]+")
        elif token == "-":
            parts.append(r"[\s\-]?")
        else:
            parts.append(re.escape(token))
    body = "".join(parts)
    return rf"(?<![A-Za-z0-9+#]){body}(?![A-Za-z0-9+#])"


class SkillTaxonomy:
    def __init__(self, entries: list[SkillEntry], categories: dict[str, str]):
        self.entries = {entry.name: entry for entry in entries}
        self.categories = categories
        self._compiled: dict[str, list[tuple[re.Pattern, str, SkillEntry]]] = {}

    @classmethod
    def from_file(cls, path: Path = TAXONOMY_PATH) -> "SkillTaxonomy":
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = [
            SkillEntry(
                name=item["name"],
                category=item["category"],
                aliases=tuple(item.get("aliases", [])),
                case_sensitive=item.get("case_sensitive", False),
                case_sensitive_aliases=item.get("case_sensitive_aliases", False),
                skills_section_only=item.get("skills_section_only", False),
                group=item.get("group"),
                implies=tuple(item.get("implies", [])),
            )
            for item in raw["skills"]
        ]
        return cls(entries, raw.get("categories", {}))

    def __len__(self) -> int:
        return len(self.entries)

    def category_of(self, skill: str) -> str:
        entry = self.entries.get(skill)
        return entry.category if entry else "other"

    def group_of(self, skill: str) -> str | None:
        entry = self.entries.get(skill)
        return entry.group if entry else None

    def related_skills(self, skill: str, candidates: list[str]) -> list[str]:
        group = self.group_of(skill)
        if not group:
            return []
        return [c for c in candidates if c != skill and self.group_of(c) == group]

    def surface_forms(self, entry: SkillEntry) -> list[tuple[str, bool]]:
        forms = [(entry.name, entry.case_sensitive)]
        forms += [(alias, entry.case_sensitive or entry.case_sensitive_aliases) for alias in entry.aliases]
        return forms

    def patterns(self, mode: ExtractionMode) -> list[tuple[re.Pattern, str, SkillEntry]]:
        if mode in self._compiled:
            return self._compiled[mode]
        compiled = []
        for entry in self.entries.values():
            if mode == "naive":
                compiled.append((re.compile(re.escape(entry.name.lower())), entry.name, entry))
                continue
            for surface, case_sensitive in self.surface_forms(entry):
                if mode == "dictionary":
                    case_sensitive = False
                flags = 0 if case_sensitive else re.IGNORECASE
                compiled.append((re.compile(_surface_pattern(surface), flags), surface, entry))
        self._compiled[mode] = compiled
        return compiled

    def find_mentions(self, unit: str, section: str = "unknown", mode: ExtractionMode = "contextual") -> list[SkillMention]:
        haystack = unit.lower() if mode == "naive" else unit
        candidates: list[SkillMention] = []
        for pattern, surface, entry in self.patterns(mode):
            if mode == "contextual" and entry.skills_section_only and section not in ("skills", "unknown_list"):
                continue
            for match in pattern.finditer(haystack):
                candidates.append(SkillMention(entry.name, unit[match.start():match.end()], section, unit, match.start(), match.end()))
        if mode != "contextual":
            return candidates
        resolved = _resolve_overlaps(candidates)
        for mention in resolved:
            mention.status = _context_status(unit, mention.start)
        return resolved

    def extract(self, text: str, section: str = "unknown", mode: ExtractionMode = "contextual") -> list[str]:
        found: dict[str, None] = {}
        for unit in segment_units(text, min_words=1):
            for mention in self.find_mentions(unit, section, mode):
                if mention.status == "affirmed":
                    found.setdefault(mention.skill, None)
        return list(found)

    def lookup(self, term: str) -> str | None:
        mentions = self.find_mentions(term, "unknown_list")
        if len(mentions) == 1 and mentions[0].end - mentions[0].start >= len(term.strip()) - 1:
            return mentions[0].skill
        return None


def _resolve_overlaps(mentions: list[SkillMention]) -> list[SkillMention]:
    ordered = sorted(mentions, key=lambda m: (-(m.end - m.start), m.start))
    kept: list[SkillMention] = []
    for mention in ordered:
        overlaps = any(mention.start < other.end and other.start < mention.end for other in kept)
        if not overlaps:
            kept.append(mention)
    return sorted(kept, key=lambda m: m.start)


def _context_status(unit: str, start: int) -> Literal["affirmed", "negated", "aspirational"]:
    window = unit[max(0, start - 60):start]
    clause = re.split(r"[.;:!?]|\bbut\b|\bwhile\b|\bhowever\b", window)[-1]
    if NEGATION_CUES.search(clause):
        return "negated"
    if ASPIRATION_CUES.search(clause):
        return "aspirational"
    return "affirmed"


def _clean_term(term: str) -> str:
    term = re.sub(r"\(.*?\)", "", term)
    return term.strip(" .-–—()[]\"'").strip()


def extract_candidate_terms(text: str, taxonomy: SkillTaxonomy, from_list: bool = True) -> list[str]:
    pieces: list[str] = []
    if from_list:
        for line in text.split("\n"):
            pieces += TERM_SPLIT.split(LIST_LABEL.sub("", line.strip()))
    else:
        for match in JD_REQUIREMENT_PHRASE.finditer(text):
            pieces += TERM_SPLIT.split(match.group(1))
    unknown: dict[str, None] = {}
    for piece in pieces:
        term = _clean_term(piece)
        words = term.split()
        if not term or not 1 <= len(words) <= 3 or term.lower() in STOP_TERMS or len(term) < 2:
            continue
        if any(w.lower() in STOP_TERMS for w in words) and len(words) == 1:
            continue
        if not re.search(r"[A-Za-z]", term) or taxonomy.find_mentions(term, "unknown_list"):
            continue
        unknown.setdefault(term, None)
    return list(unknown)[:25]


def build_skill_profile(sections: ResumeSections, taxonomy: SkillTaxonomy) -> SkillProfile:
    mentions_by_skill: dict[str, list[SkillMention]] = {}
    excluded: list[dict] = []
    no_sections_detected = not sections.found
    for section_name in sections.order:
        text = sections.get(section_name)
        if not text or (section_name == "header" and not no_sections_detected):
            continue
        for unit in segment_units(text, min_words=1):
            for mention in taxonomy.find_mentions(unit, section_name):
                if mention.status != "affirmed":
                    excluded.append({"skill": mention.skill, "reason": mention.status, "context": unit[:200]})
                    continue
                mentions_by_skill.setdefault(mention.skill, []).append(mention)

    skills: dict[str, SkillEvidence] = {}
    for name, mentions in mentions_by_skill.items():
        evidence_mentions = [m for m in mentions if m.section in EVIDENCE_SECTIONS]
        evidence_units = sorted(dict.fromkeys(m.unit for m in evidence_mentions), key=lambda u: (looks_like_entry_header(u), -len(u)))
        skills[name] = SkillEvidence(
            name=name,
            category=taxonomy.category_of(name),
            level="demonstrated" if evidence_mentions else "listed",
            sections=sorted({m.section for m in mentions}),
            mention_count=len(mentions),
            evidence=[u[:240] for u in evidence_units[:3]],
        )
    _add_implied_skills(skills, taxonomy)

    unrecognized = extract_candidate_terms(sections.get("skills"), taxonomy) if sections.get("skills") else []
    return SkillProfile(skills=skills, excluded=excluded, unrecognized_terms=unrecognized)


def _add_implied_skills(skills: dict[str, SkillEvidence], taxonomy: SkillTaxonomy) -> None:
    frontier = list(skills.values())
    while frontier:
        source = frontier.pop()
        entry = taxonomy.entries.get(source.name)
        for implied in entry.implies if entry else ():
            existing = skills.get(implied)
            if existing and not (existing.level == "listed" and source.level == "demonstrated"):
                continue
            if existing and existing.inferred_from is None:
                existing.level = "demonstrated"
                existing.evidence = existing.evidence or source.evidence
                continue
            inferred = SkillEvidence(
                name=implied,
                category=taxonomy.category_of(implied),
                level=source.level,
                sections=source.sections,
                mention_count=0,
                evidence=source.evidence,
                inferred_from=source.inferred_from or source.name,
            )
            skills[implied] = inferred
            frontier.append(inferred)


@lru_cache(maxsize=1)
def get_taxonomy() -> SkillTaxonomy:
    return SkillTaxonomy.from_file()
