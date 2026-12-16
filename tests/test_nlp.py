import pytest

from app.nlp.jd_parser import parse_job_description
from app.nlp.pdf_extraction import DocumentError, extract_text_from_pdf_bytes, validate_pdf_bytes
from app.nlp.preprocessing import logical_lines, looks_like_entry_header, normalize_text, redact_pii, segment_units, split_sentences
from app.nlp.sections import detect_header, split_sections
from app.nlp.skills import build_skill_profile


def test_normalize_text_fixes_ligatures_hyphenation_and_spacing():
    text = normalize_text("ﬁne-tuned   models\r\ndevelop-\nment​ done")
    assert "fine-tuned models" in text
    assert "development" in text
    assert "​" not in text


def test_wrapped_bullet_lines_are_merged():
    lines = ["• Built a semantic search engine over", "2,000 resumes using FAISS.", "• Deployed it."]
    assert logical_lines(lines) == [("Built a semantic search engine over 2,000 resumes using FAISS.", True), ("Deployed it.", True)]


def test_sentence_split_respects_abbreviations():
    assert split_sentences("Used tools e.g. Docker and Git. Then shipped it.") == ["Used tools e.g. Docker and Git.", "Then shipped it."]


def test_segment_units_filters_short_fragments():
    assert segment_units("Hi.\nBuilt a REST API with FastAPI.", min_words=3) == ["Built a REST API with FastAPI."]


def test_redact_pii_removes_contact_details():
    redacted = redact_pii("Mail alex@example.com, call +91 98765 43210, see github.com/alex")
    assert "alex@example.com" not in redacted and "98765" not in redacted and "github.com/alex" not in redacted


def test_entry_header_detection():
    assert looks_like_entry_header("ML Intern, Example Corp (May 2025 - Jul 2025)")
    assert not looks_like_entry_header("Reduced latency by 40% in 2024.")


@pytest.mark.parametrize(
    "line,expected",
    [("TECHNICAL SKILLS", "skills"), ("Work Experience:", "experience"), ("Projects", "projects"), ("Python, Java, SQL", None), ("Built a skills matrix tool", None)],
)
def test_section_header_detection(line, expected):
    detected = detect_header(line)
    assert (detected[0] if detected else None) == expected


def test_split_sections_with_inline_content(sample_resume_text):
    sections = split_sections(normalize_text(sample_resume_text))
    assert {"education", "skills", "experience", "projects", "achievements"} <= set(sections.found)
    assert "Alex Doe" in sections.get("header")


def test_pdf_validation_rejects_non_pdf():
    with pytest.raises(DocumentError):
        validate_pdf_bytes(b"MZ not a pdf", 1024)


def test_pdf_validation_rejects_oversized():
    with pytest.raises(DocumentError):
        validate_pdf_bytes(b"%PDF-" + b"0" * 2048, 1024)


def test_pdf_text_extraction(sample_pdf):
    text = extract_text_from_pdf_bytes(sample_pdf)
    assert "Semantic Resume Search" in text


def test_pdf_with_too_little_text_is_rejected():
    from tests.conftest import make_pdf

    with pytest.raises(DocumentError, match="scanned"):
        extract_text_from_pdf_bytes(make_pdf("Hi"))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Built services in Go with Postgres", {"Go", "PostgreSQL"}),
        ("Good knowledge of GitHub", set()),
        ("Worked in R&D on reactive systems", set()),
        ("Used JavaScript, not Java", {"JavaScript"}),
        ("Skills: sklearn, k8s, ReactJS", {"Scikit-learn", "Kubernetes", "React"}),
        ("Fine-tuned BERT with Hugging Face Transformers", {"Fine-tuning", "BERT", "Hugging Face"}),
    ],
)
def test_skill_extraction_cases(taxonomy, text, expected):
    found = set(taxonomy.extract(text, section="projects"))
    assert expected <= found
    if not expected:
        assert found == set()


def test_negated_and_aspirational_skills_are_excluded(taxonomy):
    assert taxonomy.extract("No experience with Kubernetes or Terraform, but used Docker", section="projects") == ["Docker"]
    assert taxonomy.extract("Currently learning Rust", section="summary") == []


def test_ambiguous_single_letter_skill_only_in_skills_section(taxonomy):
    assert "R" in taxonomy.extract("R, SQL, Tableau", section="skills")
    assert "R" not in taxonomy.extract("Scored R in a test", section="experience")


def test_skill_profile_distinguishes_evidence_levels(taxonomy):
    sections = split_sections("SKILLS\nPython, Docker, Tableau\nPROJECTS\n• Deployed a model with Docker and FastAPI.")
    profile = build_skill_profile(sections, taxonomy)
    assert profile.skills["Docker"].level == "demonstrated"
    assert profile.skills["Tableau"].level == "listed"
    assert profile.skills["REST APIs"].inferred_from == "FastAPI"


def test_jd_parser_separates_required_preferred_and_ignores_boilerplate(taxonomy, sample_jd_text):
    jd = parse_job_description(sample_jd_text, taxonomy)
    assert {"PyTorch", "Hugging Face", "spaCy", "SQL"} <= set(jd.required_skills)
    assert {"AWS", "LangChain"} <= set(jd.preferred_skills)
    assert not any("learning budget" in r.text for r in jd.requirements)
    assert not any(r.text.startswith("NLP Engineer") for r in jd.requirements)


def test_headers_followed_by_underline_rules_are_detected():
    text = normalize_text("Name\nProfessional Summary " + "_" * 80 + "\nML engineer.\nTechnical Skills " + "_" * 80 + "\nPython, PyTorch\nCERTIFICATIONS" + "_" * 60 + "\nAWS ML")
    assert {"summary", "skills", "certifications"} <= set(split_sections(text).found)


def test_skills_are_still_extracted_when_no_sections_are_detected(taxonomy):
    profile = build_skill_profile(split_sections("Built a PyTorch model and served it with FastAPI."), taxonomy)
    assert {"PyTorch", "FastAPI"} <= set(profile.skills)
