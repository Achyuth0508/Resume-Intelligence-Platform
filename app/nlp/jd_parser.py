import re
from dataclasses import dataclass, field
from typing import Literal

from app.nlp.preprocessing import merge_wrapped_lines, normalize_text, split_sentences
from app.nlp.skills import SkillTaxonomy, extract_candidate_terms

Priority = Literal["required", "preferred"]

PREFERRED_HEADER = re.compile(
    r"^(?:preferred|nice[\s-]to[\s-]have|good[\s-]to[\s-]have|bonus|desired|desirable|plus|optional)\b.*$|"
    r"^.*\b(?:preferred|nice[\s-]to[\s-]have|bonus points?)\b.{0,20}:?$",
    re.IGNORECASE,
)
REQUIRED_HEADER = re.compile(
    r"^(?:requirements?|required|must[\s-]have|minimum qualifications|basic qualifications|qualifications|"
    r"what you(?:'ll)? (?:need|bring)|who you are|responsibilities|what you(?:'ll)? do|key responsibilities|"
    r"the role|role overview|skills|technical skills)\b.{0,30}:?$",
    re.IGNORECASE,
)
IGNORED_HEADER = re.compile(
    r"^(?:about (?:us|the company|the team)|benefits|perks|what we offer|why join us|compensation|salary|"
    r"equal opportunity|eeo|how to apply|location|our culture)\b.{0,30}:?$",
    re.IGNORECASE,
)
PREFERRED_CUE = re.compile(
    r"\b(?:preferred|nice to have|good to have|is a plus|a plus|bonus|desirable|ideally|familiarity with|exposure to)\b",
    re.IGNORECASE,
)


@dataclass
class Requirement:
    text: str
    priority: Priority
    skills: list[str] = field(default_factory=list)


@dataclass
class JobDescription:
    text: str
    requirements: list[Requirement]
    required_skills: list[str]
    preferred_skills: list[str]
    unrecognized_terms: list[str]
    skill_mentions: dict[str, int]


def _is_title_line(line: str) -> bool:
    words = line.split()
    return (
        len(words) <= 7
        and "," not in line
        and not line.rstrip().endswith(".")
        and all(w[0].isupper() or not w[0].isalpha() for w in words)
    )


def _header_kind(line: str) -> str | None:
    if len(line) > 70 or len(line.split()) > 8:
        return None
    if IGNORED_HEADER.match(line):
        return "ignored"
    if PREFERRED_HEADER.match(line):
        return "preferred"
    if REQUIRED_HEADER.match(line):
        return "required"
    return None


def parse_job_description(text: str, taxonomy: SkillTaxonomy) -> JobDescription:
    text = normalize_text(text)
    mode: str = "required"
    requirements: list[Requirement] = []
    for index, line in enumerate(merge_wrapped_lines(text.split("\n"))):
        if index == 0 and _is_title_line(line):
            continue
        head, sep, rest = line.partition(":")
        kind = _header_kind(head if sep else line)
        if kind:
            mode = kind
            if not (sep and rest.strip()):
                continue
            line = rest.strip()
        if mode == "ignored":
            continue
        for sentence in split_sentences(line):
            skills = taxonomy.extract(sentence, section="jd")
            if len(sentence.split()) < 4 and not skills:
                continue
            priority: Priority = "preferred" if mode == "preferred" or PREFERRED_CUE.search(sentence) else "required"
            requirements.append(Requirement(text=sentence, priority=priority, skills=skills))

    mentions: dict[str, int] = {}
    required_set: set[str] = set()
    for requirement in requirements:
        for skill in requirement.skills:
            mentions[skill] = mentions.get(skill, 0) + 1
            if requirement.priority == "required":
                required_set.add(skill)

    required = [s for s in mentions if s in required_set]
    preferred = [s for s in mentions if s not in required_set]
    return JobDescription(
        text=text,
        requirements=requirements,
        required_skills=required,
        preferred_skills=preferred,
        unrecognized_terms=extract_candidate_terms(text, taxonomy, from_list=False),
        skill_mentions=mentions,
    )
