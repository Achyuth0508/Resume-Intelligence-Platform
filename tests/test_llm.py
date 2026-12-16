import json

from app.config import Settings
from app.llm.gemini_client import InsightGenerator, apply_guardrails
from app.llm.schemas import BulletRewrite, InterviewQuestion, LLMInsights
from tests.conftest import FakeLLMBackend

VALID = {
    "summary": "Strong NLP projects; missing RAG experience.",
    "recommendations": [{"title": "Quantify the web demo", "detail": "Add usage numbers.", "grounded_in": "Responsible for the web demo.", "priority": "high"}],
    "bullet_rewrites": [
        {"original": "Responsible for the web demo.", "suggestion": "Built a Gradio web demo used by [N] reviewers.", "rationale": "Action verb + placeholder"},
        {"original": "Responsible for the web demo.", "suggestion": "Built the web demo used by 500 users.", "rationale": "Invents a number"},
        {"original": "Led a team of 20 at Google.", "suggestion": "Led a team.", "rationale": "Not in resume"},
    ],
    "competency_gaps": [{"skill": "RAG", "why_it_matters": "Core requirement", "how_to_demonstrate": "Build a small RAG project"}, {"skill": "Rust", "why_it_matters": "x", "how_to_demonstrate": "y"}],
    "interview_questions": [
        {"question": "How did you evaluate your PyTorch LSTM?", "topic": "PyTorch", "based_on": "Movie review project", "difficulty": "intermediate"},
        {"question": "Explain Kotlin coroutines.", "topic": "Kotlin", "based_on": "nothing", "difficulty": "advanced"},
    ],
}


def _generator(payload, settings=None, taxonomy=None):
    from app.nlp.skills import get_taxonomy

    backend = FakeLLMBackend(payload)
    return InsightGenerator(settings or Settings(gemini_api_key=None), taxonomy or get_taxonomy(), backend), backend


def test_disabled_without_api_key(taxonomy):
    generator = InsightGenerator(Settings(gemini_api_key=None), taxonomy)
    outcome = generator.generate({}, set(), set(), [])
    assert outcome.status == "disabled"


def test_valid_output_passes_through_guardrails():
    generator, _ = _generator(json.dumps(VALID))
    outcome = generator.generate({}, {"PyTorch", "Gradio", "RNN"}, {"RAG", "PyTorch"}, ["Responsible for the web demo."])
    assert outcome.status == "ok"
    insights = outcome.insights
    assert [r.suggestion for r in insights.bullet_rewrites] == ["Built a Gradio web demo used by [N] reviewers."]
    assert [g.skill for g in insights.competency_gaps] == ["RAG"]
    assert [q.topic for q in insights.interview_questions] == ["PyTorch"]
    assert len(outcome.removed) == 4


def test_invalid_json_is_retried_then_reported_as_error():
    generator, backend = _generator("not json at all")
    outcome = generator.generate({}, set(), set(), [])
    assert outcome.status == "error"
    assert backend.calls == 2
    assert "unaffected" in outcome.message


def test_network_failure_degrades_gracefully():
    generator, backend = _generator(TimeoutError("timed out"))
    outcome = generator.generate({}, set(), set(), [])
    assert outcome.status == "error" and backend.calls == 1
    assert "TimeoutError" in outcome.message


def test_guardrail_rejects_new_skill_in_rewrite(taxonomy):
    insights = LLMInsights(
        summary="s",
        bullet_rewrites=[BulletRewrite(original="Helped with a frontend.", suggestion="Built a React and Kubernetes frontend.", rationale="r")],
        interview_questions=[InterviewQuestion(question="Why React?", topic="React", based_on="x", difficulty="foundational")],
    )
    cleaned, removed = apply_guardrails(insights, {"React"}, set(), ["Helped with a frontend."], taxonomy)
    assert cleaned.bullet_rewrites == []
    assert len(cleaned.interview_questions) == 1
    assert "Kubernetes" in removed[0]
