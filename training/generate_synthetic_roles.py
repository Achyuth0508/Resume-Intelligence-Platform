"""Generate the synthetic role-classification training corpus.

Every record is synthetic: it is assembled from role-specific vocabularies and
templates with a fixed random seed, so the file can be regenerated exactly.
Cross-role noise is injected on purpose so that neighbouring roles overlap.
"""

import argparse
import json
import random
from pathlib import Path

ROLES = {
    "AI/ML Engineer": {
        "skills": ["PyTorch", "TensorFlow", "scikit-learn", "Docker", "MLflow", "Hugging Face", "CUDA", "ONNX", "FastAPI", "Kubernetes", "AWS SageMaker", "Weights & Biases", "deep learning", "model deployment", "Keras", "computer vision", "LLMs", "feature engineering"],
        "projects": [
            "Trained a {model} on {data} and deployed it behind a FastAPI endpoint with Docker",
            "Built an end-to-end ML pipeline for {task} with automated retraining and MLflow tracking",
            "Fine-tuned a {model} for {task}, improving F1 by {n}% over the baseline",
            "Quantized and exported a {model} to ONNX, cutting inference latency by {n}%",
            "Implemented a training loop in PyTorch with mixed precision and early stopping for {task}",
            "Served a {task} model on Kubernetes with batch inference and monitoring",
            "Built a RAG pipeline with a vector database to answer questions over {data}",
        ],
        "experience": ["Machine Learning Intern", "ML Engineering Intern", "AI Research Intern", "Applied ML Intern"],
        "summary": ["Machine learning engineer focused on training and deploying models to production", "Aspiring ML engineer with experience building and serving deep learning models"],
        "models": ["ResNet-50 classifier", "gradient boosting model", "transformer model", "CNN", "YOLOv8 detector", "LSTM forecaster"],
        "tasks": ["defect detection", "churn prediction", "image classification", "demand forecasting", "fraud detection", "anomaly detection"],
    },
    "Data Scientist": {
        "skills": ["Python", "pandas", "NumPy", "scikit-learn", "statistics", "hypothesis testing", "XGBoost", "Jupyter", "SQL", "A/B testing", "regression", "R", "matplotlib", "seaborn", "time series", "feature engineering", "clustering", "machine learning"],
        "projects": [
            "Performed exploratory data analysis on {data} and built a {model} for {task}",
            "Designed an A/B test to measure the effect of {thing} with hypothesis testing",
            "Built a {model} for {task}, achieving {n}% accuracy with cross-validation",
            "Engineered features from {data} and explained predictions with SHAP values",
            "Forecasted {task} using ARIMA and Prophet time series models",
            "Segmented customers with k-means clustering on {data}",
            "Ran statistical analysis on {data} and presented insights to stakeholders",
        ],
        "experience": ["Data Science Intern", "Research Assistant (Statistics)", "Data Science Trainee", "Analytics Intern"],
        "summary": ["Data scientist who turns messy data into statistically sound models and insights", "Data science student with a strong foundation in statistics and machine learning"],
        "models": ["random forest", "logistic regression model", "XGBoost model", "gradient boosting regressor", "survival model"],
        "tasks": ["customer churn", "loan default", "sales forecasting", "price prediction", "customer lifetime value", "credit risk"],
    },
    "Data Analyst": {
        "skills": ["SQL", "Excel", "Power BI", "Tableau", "pivot tables", "data visualization", "dashboards", "data cleaning", "MySQL", "PostgreSQL", "Python", "pandas", "Google Sheets", "reporting", "KPIs", "VLOOKUP", "DAX", "statistics"],
        "projects": [
            "Built an interactive Power BI dashboard tracking {thing} KPIs for {data}",
            "Wrote SQL queries with joins and window functions to analyse {data}",
            "Cleaned and merged {data} in Excel and produced weekly reports for management",
            "Created a Tableau dashboard that visualised {thing} trends across regions",
            "Automated monthly reporting with Excel pivot tables and VLOOKUP, saving {n} hours a week",
            "Analysed {data} to identify drivers of {thing} and presented findings to stakeholders",
            "Designed KPI definitions and a reporting dashboard for {thing}",
        ],
        "experience": ["Data Analyst Intern", "Business Analyst Intern", "MIS Analyst", "Reporting Analyst Intern"],
        "summary": ["Detail-oriented data analyst skilled in SQL, Excel and dashboarding", "Analyst who builds clear dashboards and reports for business decisions"],
        "models": ["dashboard", "report", "KPI tracker"],
        "tasks": ["sales performance", "marketing spend", "inventory levels", "customer retention", "operational efficiency"],
    },
    "NLP Engineer": {
        "skills": ["NLP", "Hugging Face Transformers", "BERT", "spaCy", "NLTK", "tokenization", "named entity recognition", "text classification", "sentence embeddings", "LangChain", "LLMs", "PyTorch", "text summarization", "question answering", "TF-IDF", "word2vec", "prompt engineering", "RAG"],
        "projects": [
            "Fine-tuned BERT for {nlp_task} on {text_data}, reaching {n}% macro F1",
            "Built a named entity recognition pipeline with spaCy to extract {thing} from {text_data}",
            "Developed a retrieval-augmented question answering system over {text_data} using sentence embeddings",
            "Implemented text summarization of {text_data} with a sequence-to-sequence transformer",
            "Compared TF-IDF, word2vec and BERT embeddings for {nlp_task}",
            "Built a multilingual {nlp_task} model with Hugging Face Transformers",
            "Designed prompts and evaluation sets for an LLM-based {nlp_task} assistant",
        ],
        "experience": ["NLP Research Intern", "NLP Engineer Intern", "Computational Linguistics Intern", "Conversational AI Intern"],
        "summary": ["NLP engineer working on transformer models for text understanding", "Student specialising in natural language processing and language models"],
        "models": ["BERT", "RoBERTa", "T5", "DistilBERT"],
        "tasks": ["sentiment analysis", "intent classification", "toxic comment detection", "topic classification"],
    },
    "Backend Developer": {
        "skills": ["Java", "Spring Boot", "Node.js", "Express.js", "Go", "REST APIs", "PostgreSQL", "MySQL", "Redis", "Kafka", "Docker", "microservices", "authentication", "JWT", "GraphQL", "MongoDB", "caching", "gRPC"],
        "projects": [
            "Built a REST API with {framework} and PostgreSQL serving {n}k requests per day",
            "Designed a microservice for {thing} with Kafka-based event processing",
            "Implemented JWT authentication and role-based access control in a {framework} service",
            "Added Redis caching to the {thing} service, reducing p95 latency by {n}%",
            "Wrote database migrations and optimised SQL queries for the {thing} service",
            "Built a gRPC service in Go for {thing} with integration tests",
            "Containerised backend services with Docker and set up CI pipelines",
        ],
        "experience": ["Backend Developer Intern", "Software Engineer Intern (Backend)", "API Developer Intern", "Server-side Developer Intern"],
        "summary": ["Backend developer building reliable APIs and data-intensive services", "Engineer focused on server-side development, databases and distributed systems"],
        "models": ["service", "API"],
        "tasks": ["payments", "order management", "notifications", "user accounts", "inventory"],
    },
    "Full Stack Developer": {
        "skills": ["React", "Node.js", "Express.js", "MongoDB", "JavaScript", "TypeScript", "HTML", "CSS", "Tailwind CSS", "Next.js", "REST APIs", "Redux", "Firebase", "PostgreSQL", "Git", "responsive design", "Vercel", "authentication"],
        "projects": [
            "Built a full stack {thing} app with React, Node.js and MongoDB used by {n} users",
            "Developed a responsive {thing} website with Next.js and Tailwind CSS",
            "Implemented user authentication, REST APIs and a React frontend for a {thing} platform",
            "Created a real-time {thing} application with WebSockets and React",
            "Deployed a MERN stack {thing} application on Vercel and Render",
            "Designed reusable React components and Redux state management for a {thing} dashboard",
            "Integrated Stripe payments and email notifications into a {thing} web app",
        ],
        "experience": ["Full Stack Developer Intern", "Web Developer Intern", "Frontend Developer Intern", "MERN Stack Intern"],
        "summary": ["Full stack developer who builds complete web applications from UI to database", "Web developer comfortable across React frontends and Node.js backends"],
        "models": ["web app", "platform"],
        "tasks": ["e-commerce", "chat", "blogging", "event booking", "task management", "food delivery"],
    },
    "Software Development Engineer": {
        "skills": ["C++", "Java", "data structures", "algorithms", "object-oriented programming", "operating systems", "DBMS", "computer networks", "system design", "Git", "Linux", "Python", "multithreading", "unit testing", "competitive programming", "LeetCode", "SQL", "design patterns"],
        "projects": [
            "Implemented a {thing} in C++ using efficient data structures and algorithms",
            "Solved {n}+ problems on LeetCode and Codeforces covering graphs and dynamic programming",
            "Built a multithreaded {thing} in Java with unit tests and design patterns",
            "Designed the low level design of a {thing} system using object-oriented principles",
            "Wrote a mini {thing} to understand operating systems concepts like scheduling and paging",
            "Implemented a {thing} with a custom hash map and LRU cache",
            "Optimised a {thing} algorithm from O(n^2) to O(n log n)",
        ],
        "experience": ["Software Engineering Intern", "SDE Intern", "Software Developer Intern", "Programming Club Lead"],
        "summary": ["Software engineer with strong problem solving and computer science fundamentals", "SDE aspirant with solid data structures, algorithms and system design knowledge"],
        "models": ["system", "tool"],
        "tasks": ["file system", "key-value store", "chess engine", "compiler", "shell", "parking lot", "rate limiter"],
    },
}

NEIGHBOURS = {
    "AI/ML Engineer": ["Data Scientist", "NLP Engineer", "Backend Developer"],
    "Data Scientist": ["Data Analyst", "AI/ML Engineer"],
    "Data Analyst": ["Data Scientist"],
    "NLP Engineer": ["AI/ML Engineer", "Data Scientist"],
    "Backend Developer": ["Full Stack Developer", "Software Development Engineer"],
    "Full Stack Developer": ["Backend Developer", "Software Development Engineer"],
    "Software Development Engineer": ["Backend Developer", "Full Stack Developer"],
}

SHARED_SKILLS = ["Python", "Git", "SQL", "Linux", "Docker", "GitHub", "Java", "C++", "AWS", "JavaScript"]
DATA = ["a public Kaggle dataset", "500k e-commerce transactions", "hospital admission records", "a retail sales dataset", "IoT sensor logs", "customer support tickets", "app usage logs"]
TEXT_DATA = ["news articles", "customer reviews", "legal contracts", "support tickets", "research papers", "tweets", "medical notes"]
THINGS = ["sales", "inventory", "student attendance", "expense", "hotel booking", "library", "ride sharing", "URL shortener", "chat", "portfolio"]
FRAMEWORKS = ["Spring Boot", "Express.js", "FastAPI", "Django", "Go"]
VERBS = ["Built", "Developed", "Designed", "Implemented", "Created", "Led"]


def _fill(template: str, role: dict, rng: random.Random) -> str:
    return template.format(
        model=rng.choice(role["models"]),
        task=rng.choice(role["tasks"]),
        data=rng.choice(DATA),
        text_data=rng.choice(TEXT_DATA),
        nlp_task=rng.choice(ROLES["NLP Engineer"]["tasks"]),
        thing=rng.choice(THINGS),
        framework=rng.choice(FRAMEWORKS),
        n=rng.choice([5, 8, 12, 15, 20, 30, 40, 100, 200, 300]),
    )


def make_record(label: str, rng: random.Random, noise: float) -> str:
    role = ROLES[label]
    skills = rng.sample(role["skills"], rng.randint(5, 10)) + rng.sample(SHARED_SKILLS, rng.randint(1, 3))
    projects = [_fill(t, role, rng) for t in rng.sample(role["projects"], rng.randint(1, 3))]
    if rng.random() < noise:
        other = ROLES[rng.choice(NEIGHBOURS[label])]
        skills += rng.sample(other["skills"], rng.randint(2, 4))
        projects.append(_fill(rng.choice(other["projects"]), other, rng))
    rng.shuffle(skills)
    rng.shuffle(projects)
    parts = []
    if rng.random() < 0.6:
        parts.append(rng.choice(role["summary"]) + ".")
    parts.append("Skills: " + ", ".join(dict.fromkeys(skills)))
    parts.append("Projects: " + " ".join(p + "." for p in projects))
    if rng.random() < 0.7:
        verb = rng.choice(VERBS)
        task = _fill(rng.choice(role["projects"]), role, rng)
        parts.append(f"Experience: {rng.choice(role['experience'])}. {verb} features for the team; {task[0].lower() + task[1:]}.")
    return "\n".join(parts)


def generate(per_class: int, seed: int, noise: float) -> list[dict]:
    rng = random.Random(seed)
    records = []
    for label in ROLES:
        for _ in range(per_class):
            records.append({"text": make_record(label, rng, noise), "label": label, "source": "synthetic"})
    rng.shuffle(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.35)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "datasets" / "roles_synthetic.jsonl")
    args = parser.parse_args()
    records = generate(args.per_class, args.seed, args.noise)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} synthetic records to {args.out}")


if __name__ == "__main__":
    main()
