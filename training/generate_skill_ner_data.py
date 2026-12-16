"""Generate the synthetic span-annotated corpus for the skill NER model.

Gold spans are known by construction: skill strings are inserted into sentence
templates and their character offsets recorded. Labels therefore do not come
from the rule-based extractor. Train and test use disjoint templates, and a
pool of skill names that never appears in training measures generalisation
to skills outside the taxonomy.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.nlp.skills import get_taxonomy

OUT_DIR = ROOT / "datasets" / "skill_ner"

EXTRA_TRAIN_SKILLS = [
    "Polars", "DuckDB", "Celery", "Prometheus", "Grafana", "Ansible", "Pulumi", "Svelte", "Remix", "Deno",
    "ClickHouse", "Neo4j", "Supabase", "Prisma", "Dagster", "Prefect", "Haystack", "Triton", "Ray", "Optuna",
    "XGBoost4J", "Hydra", "Kubeflow", "Seldon", "BentoML", "TorchServe", "Flutter", "SwiftUI", "Jetpack Compose",
    "Unity", "Godot", "Elixir", "Phoenix", "Laravel", "Symfony", "Ruby on Rails", "Sinatra", "Gin", "Echo framework",
    "Fiber", "Actix", "Tokio", "Webpack", "Vite", "Rollup", "Storybook", "Cypress", "Playwright", "Selenium",
    "Postman", "Swagger", "Kong", "Istio", "Linkerd", "Consul", "Vault", "etcd", "MinIO", "Ceph",
]
EXTRA_TEST_SKILLS = [
    "Dask", "Modin", "Feast", "Evidently", "Great Expectations", "LanceDB", "vLLM", "Ollama", "DSPy", "Guidance",
    "Astro", "SolidJS", "Qwik", "Nuxt", "Gatsby", "Hono", "NestJS", "Quarkus", "Micronaut", "Ktor",
    "ScyllaDB", "CockroachDB", "TimescaleDB", "InfluxDB", "Druid", "Flink", "Beam", "NATS", "Pulsar", "Temporal",
]

TRAIN_TEMPLATES = [
    "Built a {S} pipeline to process customer data.",
    "Developed REST services using {S} and {S}.",
    "Trained models with {S} and tracked experiments in {S}.",
    "Deployed the application with {S} on {S}.",
    "Implemented caching with {S} to cut latency by 40%.",
    "Migrated the legacy system from {S} to {S}.",
    "Wrote data transformations in {S}.",
    "Designed dashboards in {S} for the sales team.",
    "Used {S}, {S} and {S} for model development.",
    "Created a chatbot powered by {S} and {S}.",
    "Automated testing with {S} and {S}.",
    "Optimised queries on {S} for faster reporting.",
    "Containerised services with {S} and orchestrated them with {S}.",
    "Integrated {S} into the existing {S} backend.",
    "Fine-tuned models using {S} on a custom dataset.",
    "Monitored production systems with {S}.",
    "Skills: {S}, {S}, {S}, {S}",
    "Tools: {S}, {S}, {S}",
    "Languages: {S}, {S}",
    "Frameworks - {S} | {S} | {S}",
    "Technologies used: {S} and {S}.",
    "Experienced in {S}, {S} and {S}.",
    "Proficient with {S}.",
    "Led the adoption of {S} across three teams.",
    "Refactored the {S} codebase to improve maintainability.",
    "Benchmarked {S} against {S} for throughput.",
    "Prototyped a recommendation engine in {S}.",
    "Set up {S} for continuous deployment.",
    "Analysed logs stored in {S}.",
    "Scaled the {S} cluster to handle peak traffic.",
    "Built the frontend in {S} with {S} for state management.",
    "Wrote ETL jobs with {S} feeding into {S}.",
    "Experimented with {S} for hyperparameter search.",
    "Served models via {S} behind an API gateway.",
    "Replaced {S} with {S}, reducing costs by 25%.",
    "Contributed bug fixes to the {S} open source project.",
    "Configured {S} for secrets management.",
    "Indexed documents in {S} for semantic search.",
    "Visualised metrics using {S}.",
    "Built mobile screens with {S}.",
    "{S} developer with two internships.",
    "Hands-on with {S} and {S}.",
    "Delivered a {S} microservice handling 2k requests per second.",
    "Tech stack: {S} / {S} / {S}",
    "Familiar with {S}.",
]
TEST_TEMPLATES = [
    "Engineered a streaming platform on {S} and {S}.",
    "Our team standardised on {S} for all new services.",
    "Wrote a prototype in {S} during the hackathon.",
    "Stack - {S}, {S}, {S}",
    "Reduced build time by moving to {S}.",
    "Evaluated {S} as an alternative to {S}.",
    "Maintained internal tooling written with {S}.",
    "Core competencies: {S}; {S}; {S}",
    "Shipped features using {S} together with {S}.",
    "Introduced {S} to validate incoming data.",
    "Gained practical experience in {S}.",
    "Ported the analytics module to {S}.",
]
NEGATIVE_SENTENCES = [
    "Good communicator and a quick learner.",
    "Go-getter who thrives in fast-paced teams.",
    "Spring 2025 exchange student at a partner university.",
    "Worked in the R&D department on reactive UI ideas.",
    "Express interest in mentoring juniors.",
    "Led a team of five during the college fest.",
    "Received the best outgoing student award.",
    "Volunteered at the local animal shelter on weekends.",
    "Captain of the university cricket team.",
    "Organised a national level technical symposium.",
    "Scored 98 percentile in the entrance examination.",
    "Graduated with distinction in 2024.",
    "Strong analytical and problem solving skills.",
    "Passionate about building products people love.",
    "Collaborated with stakeholders to define requirements.",
    "Presented quarterly results to senior leadership.",
]


def surface_pool() -> tuple[list[str], list[str]]:
    taxonomy = get_taxonomy()
    surfaces = []
    for entry in taxonomy.entries.values():
        if entry.skills_section_only:
            continue
        surfaces.append(entry.name)
        surfaces += [a for a in entry.aliases if len(a) > 2]
    return sorted(set(surfaces)), sorted(e.name for e in taxonomy.entries.values() if not e.skills_section_only)


def render(template: str, choices: list[str], rng: random.Random) -> dict:
    text, spans, cursor = "", [], 0
    parts = template.split("{S}")
    for index, part in enumerate(parts):
        text += part
        if index < len(parts) - 1:
            skill = choices[index]
            if rng.random() < 0.08:
                skill = skill.lower()
            spans.append([len(text), len(text) + len(skill)])
            text += skill
    return {"text": text, "spans": spans}


def sample(templates: list[str], pools: list[list[str]], weights: list[float], n: int, rng: random.Random, negatives: list[str], negative_rate: float) -> list[dict]:
    records = []
    for _ in range(n):
        if rng.random() < negative_rate:
            records.append({"text": rng.choice(negatives), "spans": []})
            continue
        template = rng.choice(templates)
        slots = template.count("{S}")
        choices = []
        for _ in range(slots):
            pool = rng.choices(pools, weights=weights)[0]
            choices.append(rng.choice(pool))
        records.append(render(template, choices, rng))
    return records


def write(name: str, records: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=4000)
    parser.add_argument("--val", type=int, default=400)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    taxonomy_surfaces, _ = surface_pool()
    rng.shuffle(taxonomy_surfaces)
    split = int(len(taxonomy_surfaces) * 0.85)
    seen_taxonomy, heldout_taxonomy = taxonomy_surfaces[:split], taxonomy_surfaces[split:]

    train_negatives = NEGATIVE_SENTENCES[:12]
    test_negatives = NEGATIVE_SENTENCES[12:]
    train_pools = [seen_taxonomy, EXTRA_TRAIN_SKILLS]
    train = sample(TRAIN_TEMPLATES, train_pools, [0.75, 0.25], args.train, rng, train_negatives, 0.12)
    val = sample(TRAIN_TEMPLATES, train_pools, [0.75, 0.25], args.val, rng, train_negatives, 0.12)
    test_seen = sample(TEST_TEMPLATES, [seen_taxonomy], [1.0], args.test // 2, rng, test_negatives, 0.1)
    test_unseen = sample(TEST_TEMPLATES, [EXTRA_TEST_SKILLS, heldout_taxonomy], [0.6, 0.4], args.test // 2, rng, test_negatives, 0.1)

    write("train", train)
    write("val", val)
    write("test_seen_skills", test_seen)
    write("test_unseen_skills", test_unseen)
    meta = {
        "seed": args.seed,
        "note": "Synthetic. Gold spans known by construction; not produced by the rule-based extractor.",
        "train_templates": len(TRAIN_TEMPLATES),
        "test_templates": len(TEST_TEMPLATES),
        "heldout_taxonomy_surfaces": heldout_taxonomy,
        "extra_test_skills": EXTRA_TEST_SKILLS,
        "sizes": {"train": len(train), "val": len(val), "test_seen_skills": len(test_seen), "test_unseen_skills": len(test_unseen)},
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta["sizes"]))


if __name__ == "__main__":
    main()
