import pytest
from fastapi.testclient import TestClient

from app.api import create_app


@pytest.fixture()
def client(service):
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["llm_configured"] is False
    assert body["taxonomy_size"] > 100


def test_analyze_without_jd(client, sample_pdf):
    response = client.post("/api/analyze", files={"file": ("resume.pdf", sample_pdf, "application/pdf")}, data={"use_llm": "false"})
    assert response.status_code == 200
    body = response.json()
    assert body["job_match"] is None
    assert 0 <= body["quality"]["score"] <= 100
    assert body["role"]["predictions"][0]["role"] in {"NLP Engineer", "AI/ML Engineer", "Data Scientist"}
    assert body["llm"]["status"] == "skipped"
    assert body["interview_questions"]


def test_analyze_with_jd_returns_explained_match(client, sample_pdf, sample_jd_text):
    response = client.post(
        "/api/analyze",
        files={"file": ("resume.pdf", sample_pdf, "application/pdf")},
        data={"jd_text": sample_jd_text, "use_llm": "true"},
    )
    assert response.status_code == 200
    match = response.json()["job_match"]
    assert 0 <= match["score"] <= 100
    assert {c["name"] for c in match["components"]} == {"required_skills", "preferred_skills", "requirement_coverage"}
    assert all(r["evidence"] for r in match["requirements"])
    assert response.json()["llm"]["status"] == "disabled"


def test_rejects_non_pdf_content_even_with_pdf_extension(client):
    response = client.post("/api/analyze", files={"file": ("resume.pdf", b"PK\x03\x04 zip bytes", "application/pdf")})
    assert response.status_code == 422
    assert "not a valid PDF" in response.json()["detail"]


def test_rejects_empty_file(client):
    response = client.post("/api/analyze", files={"file": ("resume.pdf", b"", "application/pdf")})
    assert response.status_code == 422


def test_rejects_corrupted_pdf(client):
    response = client.post("/api/analyze", files={"file": ("resume.pdf", b"%PDF-1.4 garbage" * 10, "application/pdf")})
    assert response.status_code == 422


def test_rejects_oversized_jd(client, sample_pdf):
    response = client.post("/api/analyze", files={"file": ("resume.pdf", sample_pdf, "application/pdf")}, data={"jd_text": "x" * 20001})
    assert response.status_code == 422


def test_missing_file_is_validation_error(client):
    assert client.post("/api/analyze", data={"jd_text": "hello"}).status_code == 422


def test_serves_built_frontend_without_shadowing_api(service, tmp_path, monkeypatch):
    import dataclasses

    import app.api as api_module

    (tmp_path / "index.html").write_text("<!DOCTYPE html><title>dashboard</title>", encoding="utf-8")
    monkeypatch.setattr(api_module, "settings", dataclasses.replace(api_module.settings, frontend_dist=str(tmp_path)))
    with TestClient(create_app(service)) as test_client:
        assert "dashboard" in test_client.get("/").text
        assert test_client.get("/api/health").json()["status"] == "ok"
