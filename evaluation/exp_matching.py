import argparse
import json
import time
import warnings

import numpy as np
from common import DATASETS, save_result
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from app.config import settings
from app.ml.embeddings import SentenceTransformerEmbedder, cosine_matrix
from app.ml.matching import match_resume_to_jd
from app.nlp.jd_parser import parse_job_description
from app.nlp.preprocessing import normalize_text
from app.nlp.sections import split_sections
from app.nlp.skills import build_skill_profile, get_taxonomy
from app.scoring.compatibility import assess_compatibility

warnings.filterwarnings("ignore")

METHODS = {
    "keyword_jaccard": "Jaccard overlap of extracted taxonomy skills",
    "tfidf_cosine": "Cosine of TF-IDF vectors fitted on the 21 documents",
    "embedding_document": "Cosine of whole-document embeddings (truncated at the model's max sequence length; original approach)",
    "embedding_chunked": "Requirement-level coverage: mean calibrated best-match cosine between JD requirements and resume evidence sentences",
    "hybrid_compatibility": "Full job compatibility score (skill evidence + requirement coverage)",
}
DEFAULT_MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5", "sentence-transformers/all-mpnet-base-v2"]


def relevance(resume_role: str, jd_role: str, adjacent: dict) -> int:
    if resume_role == jd_role:
        return 2
    return 1 if resume_role in adjacent.get(jd_role, []) else 0


def ndcg_at_k(ranked_relevance: list[int], k: int = 5) -> float:
    gains = [(2**r - 1) / np.log2(i + 2) for i, r in enumerate(ranked_relevance[:k])]
    ideal = [(2**r - 1) / np.log2(i + 2) for i, r in enumerate(sorted(ranked_relevance, reverse=True)[:k])]
    return float(sum(gains) / sum(ideal)) if sum(ideal) else 0.0


def ranking_metrics(scores: np.ndarray, rel: np.ndarray) -> dict:
    per_query = {"mrr": [], "ndcg@5": [], "p@2": [], "auc": []}
    for q in range(scores.shape[0]):
        order = np.argsort(-scores[q])
        ranked = rel[q][order]
        first = next((i for i, r in enumerate(ranked) if r == 2), None)
        per_query["mrr"].append(1.0 / (first + 1) if first is not None else 0.0)
        per_query["ndcg@5"].append(ndcg_at_k(list(ranked)))
        per_query["p@2"].append(float(np.mean(ranked[:2] == 2)))
        per_query["auc"].append(float(roc_auc_score(rel[q] == 2, scores[q])))
    return {k: round(float(np.mean(v)), 4) for k, v in per_query.items()}


def run_for_model(model_name: str, data: dict, taxonomy) -> dict:
    load_start = time.perf_counter()
    embedder = SentenceTransformerEmbedder(model_name, cache_size=0)
    load_seconds = time.perf_counter() - load_start
    resumes, jds = data["resumes"], data["job_descriptions"]
    rel = np.array([[relevance(r["role"], j["role"], data["adjacent_roles"]) for r in resumes] for j in jds])

    parsed_resumes = []
    for r in resumes:
        sections = split_sections(normalize_text(r["text"]))
        parsed_resumes.append((sections, build_skill_profile(sections, taxonomy)))
    parsed_jds = [parse_job_description(j["text"], taxonomy) for j in jds]

    scores = {m: np.zeros(rel.shape) for m in METHODS}
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit([r["text"] for r in resumes] + [j["text"] for j in jds])
    tfidf_sim = (tfidf.transform([j["text"] for j in jds]) @ tfidf.transform([r["text"] for r in resumes]).T).toarray()
    doc_sim = cosine_matrix(embedder.encode([j["text"] for j in jds]), embedder.encode([r["text"] for r in resumes]))

    best_match = {"relevant": [], "adjacent": [], "unrelated": []}
    encode_start = time.perf_counter()
    for q, jd in enumerate(parsed_jds):
        jd_skills = set(jd.required_skills) | set(jd.preferred_skills)
        for d, (sections, profile) in enumerate(parsed_resumes):
            resume_skills = set(profile.skills)
            scores["keyword_jaccard"][q, d] = len(jd_skills & resume_skills) / len(jd_skills | resume_skills or {""})
            scores["tfidf_cosine"][q, d] = tfidf_sim[q, d]
            scores["embedding_document"][q, d] = doc_sim[q, d]
            match = match_resume_to_jd(sections, profile, jd, taxonomy, embedder, settings.calibration)
            scores["embedding_chunked"][q, d] = match.requirement_coverage
            scores["hybrid_compatibility"][q, d] = assess_compatibility(match, settings.compatibility_weights, settings.evidence_credit).score
            bucket = ["unrelated", "adjacent", "relevant"][rel[q, d]]
            best_match[bucket] += [m.similarity for m in match.requirement_matches]
    pipeline_seconds = time.perf_counter() - encode_start

    sentences = [s for sections, _ in parsed_resumes for s in sections.text_for(tuple(sections.order)).split("\n") if s.strip()] * 3
    throughput_start = time.perf_counter()
    embedder.model.encode(sentences, batch_size=32, show_progress_bar=False)
    throughput = len(sentences) / (time.perf_counter() - throughput_start)

    distribution = {
        k: {"n": len(v), "mean": round(float(np.mean(v)), 4), "p25": round(float(np.percentile(v, 25)), 4), "p75": round(float(np.percentile(v, 75)), 4)}
        for k, v in best_match.items()
    }
    return {
        "model": model_name,
        "dimension": embedder.dimension,
        "max_seq_length": embedder.max_seq_length,
        "parameters_millions": round(sum(p.numel() for p in embedder.model.parameters()) / 1e6, 1),
        "load_seconds": round(load_seconds, 2),
        "encode_sentences_per_second_cpu": round(throughput, 1),
        "full_pipeline_seconds_98_pairs": round(pipeline_seconds, 2),
        "methods": {m: ranking_metrics(scores[m], rel) for m in METHODS},
        "requirement_best_match_cosine": distribution,
    }


def evaluate(models: list[str]) -> dict:
    data = json.loads((DATASETS / "matching_eval.json").read_text(encoding="utf-8"))
    taxonomy = get_taxonomy()
    return {
        "dataset": {"resumes": len(data["resumes"]), "job_descriptions": len(data["job_descriptions"]), "pairs": len(data["resumes"]) * len(data["job_descriptions"])},
        "metrics": {
            "mrr": "reciprocal rank of the first same-role resume",
            "ndcg@5": "graded nDCG (same role = 2, adjacent = 1)",
            "p@2": "fraction of the top 2 that are same-role (each JD has exactly 2)",
            "auc": "ROC-AUC separating same-role resumes from all others, per JD",
        },
        "method_descriptions": METHODS,
        "models": [run_for_model(m, data, taxonomy) for m in models],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = parser.parse_args()
    output = evaluate(args.models)
    save_result("matching_and_embeddings", output)
    for model in output["models"]:
        print(f"\n{model['model']} dim={model['dimension']} params={model['parameters_millions']}M {model['encode_sentences_per_second_cpu']} sent/s")
        for method, m in model["methods"].items():
            print(f"  {method:<22} MRR={m['mrr']:.3f} nDCG@5={m['ndcg@5']:.3f} P@2={m['p@2']:.3f} AUC={m['auc']:.3f}")
        print("  best-match cosine:", model["requirement_best_match_cosine"])
