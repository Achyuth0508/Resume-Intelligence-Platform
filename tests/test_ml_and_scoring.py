import numpy as np
import pytest

from app.config import CompatibilityWeights, EvidenceCredit, QualityWeights, SimilarityCalibration
from app.ml.embeddings import cosine_matrix, l2_normalize, mean_pool
from app.ml.matching import build_resume_chunks, calibrate, match_resume_to_jd
from app.nlp.jd_parser import parse_job_description
from app.nlp.preprocessing import normalize_text
from app.nlp.sections import split_sections
from app.nlp.skills import build_skill_profile
from app.scoring.compatibility import assess_compatibility, band_for
from app.scoring.quality import assess_bullet, assess_quality, split_projects


def test_cosine_matrix_is_scale_invariant_and_bounded():
    a = np.array([[1.0, 0.0], [3.0, 4.0]])
    b = np.array([[2.0, 0.0], [-1.0, 0.0]])
    sims = cosine_matrix(a, b)
    assert sims[0, 0] == pytest.approx(1.0)
    assert sims[0, 1] == pytest.approx(-1.0)
    assert np.all(np.abs(sims) <= 1.0 + 1e-6)


def test_mean_pool_returns_unit_vector():
    vector = mean_pool(l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]])))
    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_calibration_clips_to_unit_interval():
    calibration = SimilarityCalibration(floor=0.2, ceiling=0.6)
    assert calibrate(0.1, calibration) == 0.0
    assert calibrate(0.4, calibration) == pytest.approx(0.5)
    assert calibrate(0.9, calibration) == 1.0


def test_hashing_embedder_produces_normalized_vectors(embedder):
    vectors = embedder.encode(["python fastapi", "python fastapi", "chess engine"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    sims = cosine_matrix(vectors, vectors)
    assert sims[0, 1] > sims[0, 2]


def test_resume_chunks_are_deduplicated_and_skip_header(sample_resume_text):
    chunks = build_resume_chunks(split_sections(normalize_text(sample_resume_text)))
    assert all(c.section != "header" for c in chunks)
    assert len({c.text.lower() for c in chunks}) == len(chunks)


def test_matching_explains_requirements_and_skill_gaps(taxonomy, embedder, sample_resume_text, sample_jd_text):
    sections = split_sections(normalize_text(sample_resume_text))
    profile = build_skill_profile(sections, taxonomy)
    jd = parse_job_description(sample_jd_text, taxonomy)
    result = match_resume_to_jd(sections, profile, jd, taxonomy, embedder, SimilarityCalibration())
    statuses = {m.skill: m.status for m in result.skill_matches}
    assert statuses["FastAPI"] == "demonstrated"
    assert statuses["SQL"] == "listed"
    assert statuses["AWS"] == "missing"
    assert statuses["Named Entity Recognition"] == "related"
    assert all(r.evidence_section != "skills" for r in result.requirement_matches)
    assert 0.0 <= result.requirement_coverage <= 1.0
    high = [m for m in result.skill_matches if m.learning_priority == "high"]
    assert high and all(m.priority == "required" and m.status == "missing" for m in high)


def test_role_classifier_predicts_and_explains(role_classifier):
    result = role_classifier.predict("Fine-tuned BERT for named entity recognition with spaCy and Hugging Face transformers")
    assert result.predictions[0].role == "NLP Engineer"
    assert sum(p.probability for p in result.predictions) <= 1.0 + 1e-6
    assert result.supporting_terms


def test_role_classifier_backend_profile(role_classifier):
    result = role_classifier.predict("Built REST APIs with Spring Boot, PostgreSQL, Redis caching and Kafka microservices")
    assert result.predictions[0].role == "Backend Developer"


def test_bullet_assessment_rewards_action_and_metrics(taxonomy):
    strong = assess_bullet("Reduced inference latency by 40% by quantizing a PyTorch model to ONNX.", "projects", taxonomy)
    weak = assess_bullet("Worked on the web demo.", "projects", taxonomy)
    assert strong.score > 0.9 and not strong.issues
    assert weak.score < 0.2 and weak.issues[0] == "uses passive or vague phrasing"


def test_split_projects_groups_bullets_under_titles():
    projects = split_projects("Search Engine\n• Built a search engine.\n• Evaluated recall.\nChess Bot\n• Wrote a chess bot in C++.")
    assert [p[0] for p in projects] == ["Search Engine", "Chess Bot"]
    assert len(projects[0][1]) == 2


def test_quality_score_is_weighted_mean_of_components(taxonomy, sample_resume_text):
    sections = split_sections(normalize_text(sample_resume_text))
    report = assess_quality(sections, build_skill_profile(sections, taxonomy), taxonomy, QualityWeights())
    expected = 100 * sum(c.contribution for c in report.components.values()) / sum(c.weight for c in report.components.values())
    assert report.score == pytest.approx(expected, abs=0.1)
    assert 0 <= report.score <= 100


def test_quality_score_ignores_institute_prestige(taxonomy, sample_resume_text):
    weights = QualityWeights()
    def score(text):
        sections = split_sections(normalize_text(text))
        return assess_quality(sections, build_skill_profile(sections, taxonomy), taxonomy, weights).score
    swapped = sample_resume_text.replace("Example Institute of Technology", "Indian Institute of Technology Bombay")
    assert score(sample_resume_text) == score(swapped)


def test_empty_resume_scores_zero_components(taxonomy):
    sections = split_sections("Just a name")
    report = assess_quality(sections, build_skill_profile(sections, taxonomy), taxonomy, QualityWeights())
    assert report.score < 15


def test_compatibility_renormalizes_missing_components(taxonomy, embedder, sample_resume_text):
    sections = split_sections(normalize_text(sample_resume_text))
    profile = build_skill_profile(sections, taxonomy)
    jd = parse_job_description("Requirements\n- Python and PyTorch for model training.", taxonomy)
    match = match_resume_to_jd(sections, profile, jd, taxonomy, embedder, SimilarityCalibration())
    report = assess_compatibility(match, CompatibilityWeights(), EvidenceCredit())
    assert "preferred_skills" not in report.components
    assert 0 <= report.score <= 100


@pytest.mark.parametrize("score,band", [(85, "Strong alignment"), (55, "Moderate alignment"), (35, "Limited alignment"), (5, "Low alignment")])
def test_bands(score, band):
    assert band_for(score) == band


def test_labelled_bullets_are_judged_on_their_verb(taxonomy):
    bullet = assess_bullet("Leadership & Strategy: Led a team of 4 to deploy PyTorch models, cutting latency by 30%.", "experience", taxonomy)
    assert "does not open with a strong action verb" not in bullet.issues


def test_inline_titled_project_bullets_are_separate_projects():
    projects = split_projects("• Chatbot (LLM): Built a RAG chatbot with LangChain.\n• AutoML Studio: Built a low-code ML platform.")
    assert [p[0] for p in projects] == ["Chatbot (LLM)", "AutoML Studio"]


def test_capitalised_wrapped_line_joins_previous_bullet():
    from app.nlp.preprocessing import logical_lines

    lines = ["• Engineered multi-agent systems with LangChain and Graph", "DBs to enhance automation across many domains."]
    assert len(logical_lines(lines)) == 1
