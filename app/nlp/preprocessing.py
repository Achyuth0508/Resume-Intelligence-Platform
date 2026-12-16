import re
import unicodedata

BULLET_CHARS = "\u2022\u25cf\u25cb\u25e6\u25aa\u25ab\u25a0\u25a1\u25ba\u25b8\u25b9\u27a2\u27a4\u2192\u2043\u2219\u00b7\uf0b7\uf0a7\uf076\uf0d8\uf0fc\u2023\u2043"
BULLET_LINE = re.compile(rf"^\s*(?:[{re.escape(BULLET_CHARS)}]|[-*\u2013\u2014](?=\s))\s*")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "Dr.", "Mr.", "Ms.", "Inc.", "Ltd.", "Jr.", "Sr.")

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_CANDIDATE = re.compile(r"\+?\(?\d[\d\s().-]{7,}\d")
MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DATE_RANGE = re.compile(
    rf"(?:{MONTH}\s*)?(?:19|20)\d{{2}}\s*(?:-|\u2013|\u2014|to)\s*(?:(?:{MONTH}\s*)?(?:19|20)\d{{2}}|present|current|now|ongoing)",
    re.IGNORECASE,
)
URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin\.com|github\.com)/\S+", re.IGNORECASE)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    text = re.sub(r"[\u200b-\u200f\u00ad\ufeff]", "", text)
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = "".join(ch for ch in text if ch == "\n" or ch.isprintable() or ch in BULLET_CHARS)
    text = re.sub(r"[_=~\u2014\u2500\u2501]{3,}|-{4,}", " ", text)
    lines = [re.sub(r"[ \u00a0]{2,}", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_bullet_line(line: str) -> bool:
    return bool(BULLET_LINE.match(line))


def strip_bullet(line: str) -> str:
    return BULLET_LINE.sub("", line, count=1).strip()


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?", ":", ";"))


def logical_lines(lines: list[str]) -> list[tuple[str, bool]]:
    units: list[list] = []
    current_is_bullet = False
    for raw in lines:
        line = raw.strip()
        if not line:
            current_is_bullet = False
            continue
        if is_bullet_line(line):
            units.append([strip_bullet(line), True])
            current_is_bullet = True
            continue
        continues_previous = (
            units
            and current_is_bullet
            and not _ends_sentence(units[-1][0])
            and (
                line[0].islower()
                or line[0].isdigit()
                or line[0] in "(&,"
                or (line.rstrip().endswith(".") and len(line.split()) >= 6)
            )
        )
        if continues_previous:
            units[-1][0] = f"{units[-1][0]} {line}"
        else:
            units.append([line, False])
            current_is_bullet = False
    return [(text, bullet) for text, bullet in units if text]


def merge_wrapped_lines(lines: list[str]) -> list[str]:
    return [text for text, _ in logical_lines(lines)]


def looks_like_entry_header(line: str) -> bool:
    return bool(DATE_RANGE.search(line)) and not _ends_sentence(line)


def split_sentences(text: str) -> list[str]:
    protected = text
    for index, abbr in enumerate(ABBREVIATIONS):
        protected = protected.replace(abbr, f"\x00{index}\x00")
    parts = SENTENCE_BOUNDARY.split(protected)
    restored = []
    for part in parts:
        for index, abbr in enumerate(ABBREVIATIONS):
            part = part.replace(f"\x00{index}\x00", abbr)
        part = part.strip()
        if part:
            restored.append(part)
    return restored


def segment_units(text: str, min_words: int = 3) -> list[str]:
    units = []
    for logical_line in merge_wrapped_lines(text.split("\n")):
        for sentence in split_sentences(logical_line):
            if len(sentence.split()) >= min_words:
                units.append(sentence)
    return units


def redact_pii(text: str) -> str:
    text = EMAIL.sub("[email]", text)
    text = URL.sub("[link]", text)
    return PHONE_CANDIDATE.sub(lambda m: "[phone]" if len(re.sub(r"\D", "", m.group())) >= 9 else m.group(), text)


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))
