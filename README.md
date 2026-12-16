# Resume Intelligence Platform

An NLP/ML system that analyses a resume PDF, optionally against a job description, and explains every number it produces. It extracts and normalises skills and records whether each one is **demonstrated** in a project or job or only **listed**. It matches job requirements to resume sentences with sentence embeddings, predicts suitable roles with a trained classifier, and computes two separate transparent scores. An LLM (Gemini) is used only for explanation and generation, behind schema validation and anti-fabrication guardrails.

> Scores are explainable heuristics, not an official ATS score or a hiring probability. Cosine similarities are not calibrated probabilities. The role classifier is trained on synthetic data.

## 1. Problem statement

Keyword-based resume checkers have three common failures:
- They count a skill whether or not the candidate ever used it.
- They match substrings, so "Go" is found in "good" and "Git" in "GitHub".
- They report one opaque percentage that mixes resume quality with job fit.

This project separates those concerns:

| Question | Component | Technique |
|---|---|---|
| Which skills does the resume show, and with what evidence? | Skill extractor | Taxonomy + rules + context filtering |
| How well written is the resume, independent of any job? | Quality score (A) | Explainable weighted components |
| How well does it fit *this* job? | Compatibility score (B) | Skill evidence + embedding requirement coverage |
| Which roles does it resemble? | Role classifier | TF-IDF + logistic regression (trained) |
| What should the candidate change or prepare? | Insights | Templates + Gemini with guardrails |

## 2. Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> V[Content validation<br/>magic bytes, size, pages]
    V --> X[pypdf text extraction]
    X --> N[Normalisation<br/>NFKC, ligatures, hyphenation]
    N --> S[Section segmentation]
    S --> K[Skill extraction<br/>taxonomy + context rules]
    K --> P[Skill profile<br/>demonstrated / listed / inferred]
    S --> Q[Quality score A]
    P --> Q
    S --> R[Role classifier<br/>TF-IDF + LogReg]
    JD[Job description] --> J[JD parser<br/>required vs preferred]
    J --> M[Matcher<br/>MiniLM embeddings]
    S --> M
    P --> M
    M --> C[Compatibility score B]
    P --> T[Template interview questions]
    Q --> L[Gemini insights<br/>schema + guardrails]
    C --> L
    Q & C & R & T & L --> API[FastAPI /api/analyze] --> UI[React dashboard]
```

```
app/
  api.py              FastAPI routes, upload validation, CORS
  pipeline.py         AnalysisService: orchestrates the pipeline, dependency-injectable
  config.py           Settings from environment; all scoring weights and thresholds
  schemas.py          Pydantic response models
  data/skills_taxonomy.json   142 skills, aliases, categories, substitution groups, implications
  nlp/  pdf_extraction.py, preprocessing.py, sections.py, skills.py, jd_parser.py
  ml/   embeddings.py, matching.py, role_classifier.py, skill_ner.py
  scoring/ quality.py, compatibility.py
  llm/  gemini_client.py, schemas.py, interview.py
training/   generate_synthetic_roles.py, train_role_classifier.py, generate_skill_ner_data.py, train_skill_ner.py
evaluation/ exp_skill_extraction.py, exp_role_classification.py, exp_matching.py, run_all.py, results/
datasets/   synthetic and hand-written annotated data
tests/      65 pytest tests (no network, no model download required)
resume-frontend-v2/  React + Vite dashboard
```

## 3. Technology stack

- **NLP / ML:** Python, sentence-transformers (all-MiniLM-L6-v2), scikit-learn, NumPy, pypdf
- **LLM:** Google Gemini via `google-genai`, with structured JSON output validated by Pydantic
- **Backend:** FastAPI, Pydantic v2, Uvicorn
- **Frontend:** React 18, Vite, plain CSS (no UI framework)
- **Testing:** pytest, FastAPI TestClient, reportlab (test PDFs)

## 4. NLP pipeline

1. **PDF validation.** The server checks the `%PDF-` magic bytes, not the file extension. It enforces a size limit (5 MB) and a page limit (6), and rejects encrypted PDFs. It also rejects scanned PDFs, detected as fewer than 200 extractable characters. Files are processed in memory and never written to disk.
2. **Normalisation.** Unicode NFKC folds ligatures such as `ﬁ` into `fi`. The normaliser rejoins words hyphenated across lines, removes zero-width characters, unifies quotes, and keeps the private-use bullet glyphs that PDF fonts emit.
3. **Logical lines.** Wrapped continuation lines are merged back into their bullet, and the bullet flag is preserved.
4. **Sentence segmentation.** A regex splitter that protects abbreviations such as "e.g." and "Inc.".
5. **Section segmentation.** A header must equal a known alias, optionally followed by `:` and inline content. The original version matched any short line containing the word "skills" or "tools", which turned content lines into headers.
6. **Entry headers.** Lines with date ranges ("May 2025 - Jul 2025") are identified so they are not scored as bullets.
7. **PII redaction** (email, phone, URLs) before any text is sent to the LLM. The header section, which holds the name, is never sent.

## 5. Skill extraction

The taxonomy is a JSON file: adding a skill means adding a JSON entry, with no code change. Each entry has a canonical name, category, aliases, and optional flags:

- `case_sensitive` handles ambiguous names. `Go` and `JAX` are case-sensitive, and `R` and `C` are matched only inside the skills section.
- `group` marks substitutable skills such as PyTorch/TensorFlow and AWS/GCP/Azure. It is used to give "related skill" partial credit.
- `implies` marks hierarchical knowledge: FastAPI implies REST APIs, and BERT implies Transformers and NLP. Inferred skills are labelled `inferred_from`.

Extraction steps:
1. Word-boundary regexes over names and aliases. Hyphen and space variants are interchangeable: "fine-tuning", "fine tuning" and "finetuning" all match.
2. **Overlap resolution.** The longest span wins: "Hugging Face Transformers" is not also counted as "Transformers".
3. **Context filtering.** Negation ("no experience with Kubernetes or Terraform") and aspiration ("currently learning Rust") exclude the mention. Excluded mentions are shown in the UI.
4. **Evidence levels.** A skill is *demonstrated* if it appears in an experience, project, publication or achievement sentence, and *listed* if it appears only in skills, summary or certifications. The supporting sentences are returned.
5. **Phrase extraction.** Skills-section terms and JD phrases such as "experience with X, Y" that are not in the taxonomy are surfaced as candidates for extending it.

### Fine-tuned skill NER (DistilBERT token classification)

A second, **trained** extractor complements the rules. `distilbert-base-cased` is fine-tuned with BIO labels (`O`, `B-SKILL`, `I-SKILL`) in a plain PyTorch training loop (AdamW, lr 5e-5, linear warm-up, 3 epochs, CPU, 12 minutes). Labels are aligned to subword tokens through the tokenizer's offset mapping.

- **Data:** 4,000 synthetic training sentences from `training/generate_skill_ner_data.py`. Gold spans are known **by construction** (skills are inserted into templates), so labels do not come from the rule extractor; training the model on rule output would only teach it to copy the rules.
- **Generalisation tests:** the test templates are disjoint from the training templates. 15% of taxonomy surface forms and 30 extra tools (Dask, NestJS, Flink, …) never appear in training.
- **Role in the product:** spans the taxonomy does not contain, with confidence ≥ 0.8, are shown as "discovered skills" for review. **They do not affect any score**; a test asserts the scores are identical with and without the model.

| Test set | Rules F1 | NER F1 | Hybrid F1 |
|---|---|---|---|
| Seen skills, unseen templates | **1.000** | 0.875 | 0.886 |
| Unseen skills (recall on skills outside the taxonomy) | 0.545 (0.0%) | **0.864 (99.6%)** | 0.869 (99.6%) |
| Hand-written 40 sentences (canonical names) | **0.964** | 0.720 | 0.907 |

Validation F1 reached 1.0. That is not informative, because validation shares templates with training. The model generalises to unseen skill *names* but has sloppier span boundaries ("Redis caching") and no negation handling, and merging it into the main list lowers hand-written F1. That measurement is why rules drive the scores and the model is used only for discovery. On a real two-page resume it surfaced LangGraph, AutoGen, ZenML, Neo4j, Heroku and Cloud Run, which the taxonomy lacks. Cost: roughly 0.1–1 s extra CPU latency per resume and about 275 MB of extra memory; set `USE_SKILL_NER=false` to disable it.

Reproduce: `python training/generate_skill_ner_data.py`, `python training/train_skill_ner.py`, `python evaluation/exp_skill_ner.py`. The trained model (260 MB) is saved in `models/skill_ner/`, which is gitignored.

**Design decision, measured:** for related-skill credit I first tried cosine similarity between skill-name embeddings. MiniLM gives Flask~FastAPI = 0.23, LangChain~LlamaIndex = 0.12 and Spring Boot~Django = 0.10, while Java~Python = 0.45. Short tool names carry little semantic signal, so I replaced this with explicit substitution groups, which are deterministic and testable.

## 6. Embeddings and semantic matching

- **Model:** `all-MiniLM-L6-v2` (384-dim, 22.7M parameters), loaded **once** at startup with a thread-safe LRU embedding cache. The original code reloaded the model on every request.
- **Why not embed the whole resume?** MiniLM truncates input at 256 word pieces, so a whole-resume embedding silently ignores most of the document. This project embeds sentence-level chunks instead.
- **Requirement level.** Each JD requirement sentence *r* is compared with every resume evidence sentence *c*. The score is s(r) = max_c cos(e_r, e_c), and the argmax sentence is returned as evidence. Only evidence sections are used here. Including the skills *list* produced spurious matches, for example "Experience with AWS" scoring 0.62 against a keyword line that lacks AWS, and it double-counted what skill coverage already measures.
- **Section level.** The cosine between the mean-pooled JD embedding and each section's mean-pooled embedding.
- **Document level.** The cosine of mean-pooled chunk embeddings.

**What cosine similarity is not.** Raw cosine between sentence embeddings is a geometric quantity. Its range depends on the model and is not a probability. The original code reported `(cos + 1) / 2 × 100` as a "match %", which pushed every resume into roughly the 55–75% band. This version shows raw cosines and uses an explicit, documented linear rescaling only inside the coverage component: coverage(s) = clip((s − 0.20) / (0.60 − 0.20), 0, 1). A requirement is "strong" if s ≥ 0.45.

The constants are grounded in measurement on the evaluation set. For MiniLM, the mean best-match cosine is 0.196 for unrelated resume/JD pairs, 0.254 for adjacent roles, and 0.395 for same-role pairs (75th percentile 0.479). They are **model-specific**. BAAI/bge-small-en-v1.5 produces compressed cosines (0.60–0.71 across all three groups), so the same constants saturate and its chunked score collapses (AUC 0.80). Changing the embedding model requires recalibration.

## 7. Role classification (trained ML)

- **Labels:** AI/ML Engineer, Data Scientist, Data Analyst, NLP Engineer, Backend Developer, Full Stack Developer, Software Development Engineer.
- **Training data:** 420 **synthetic** profiles (60 per role) from `training/generate_synthetic_roles.py`, seeded and reproducible. 35% of profiles get deliberate cross-role noise so that neighbouring roles overlap.
- **Test data:** 49 **hand-written** profiles: 35 short profiles plus the 14 matching-evaluation resumes. They were written independently of the generator's templates and never used for training or model selection. The maximum TF-IDF cosine between any test and any training document is 0.41, so there are no near-duplicates.
- **Models compared:** TF-IDF + Complement Naive Bayes (baseline), TF-IDF + Logistic Regression, TF-IDF + Linear SVM (Platt-calibrated), and MiniLM embeddings + Logistic Regression. TF-IDF is fitted inside each CV fold through a scikit-learn `Pipeline` to prevent leakage.
- **Served model:** TF-IDF + Logistic Regression. All four models' held-out confidence intervals overlap, so accuracy does not decide the choice. Logistic Regression gives probabilities and a direct explanation: the top contributing n-grams are tf-idf × class coefficient, shown in the UI.

## 8. Scoring

### A. Resume quality score (job-independent)

| Component | Weight | Computation |
|---|---|---|
| Structure | 0.15 | Fraction of 6 checks: education, skills, projects-or-experience, email, 300–1000 words, ≥5 bullets |
| Bullet impact | 0.30 | Mean bullet score: action verb 0.35 + quantified result 0.35 + named technology 0.15 + length 8–40 words 0.15, minus 0.25 for vague openers ("worked on", "responsible for") |
| Skill evidence | 0.25 | demonstrated / total skills, scaled down when fewer than 6 skills are recognised |
| Project depth | 0.30 | Mean over the top 4 projects of 5 binary signals: ≥2 technologies, quantified outcome, evaluation or deployment evidence, implementation verbs, ≥25 words |

**Removed from the original:** the CGPA score, the college-prestige ("tier-1 institute") bonus, the default 60% education score for missing data, and keyword weights that counted a term once in the skills text (which was doubled) and again in projects. A test asserts that changing the institute name does not change the score.

### B. Job compatibility score

| Component | Weight | Computation |
|---|---|---|
| Required skills | 0.45 | Mean credit per required JD skill: demonstrated 1.0, listed 0.6, related (substitution group) 0.35, missing 0 |
| Preferred skills | 0.15 | Same, over preferred skills |
| Requirement coverage | 0.40 | Priority-weighted mean of calibrated best-match cosines (required 1.0, preferred 0.5) |

If a component cannot be computed, for example because the JD lists no preferred skills, the remaining weights are renormalised. All weights and credits live in `app/config.py`. Missing skills get a learning priority: high for missing required skills, medium for related-only required skills or missing preferred ones, low for related preferred skills.

## 9. LLM integration

Gemini is called **once** per analysis, and only if a key is configured and the user requests it. It receives the structured analysis and a PII-redacted excerpt and returns JSON constrained by a Pydantic schema: summary, recommendations with `grounded_in` citations, bullet rewrites, competency gaps, and interview questions. The response is validated, with one retry if it doesn't match the schema. Network or API errors degrade to `status: "error"` without affecting the rest of the analysis.

**Guardrails** apply to the parsed output, not just the prompt:
- A bullet rewrite is dropped if its "original" text is not found in the resume (fuzzy match ≥ 0.85).
- A rewrite is dropped if it introduces numbers that aren't in the original. Placeholders such as `[X%]` are allowed.
- A rewrite is dropped if it adds skills the candidate doesn't have.
- A competency gap is dropped unless the job description asks for that skill.
- An interview question is dropped if it references skills that appear in neither the resume nor the JD.

Removed items are listed in the UI. Without an API key, **template interview questions** are still generated. Each one cites the resume sentence it probes or the JD requirement it comes from.

## 10. Experiments and actual results

Reproduce with `python evaluation/run_all.py`. Results are written to `evaluation/results/`. These numbers come from the committed datasets and have not been tuned on the test sets.

### C. Skill extraction: 40 annotated sentences, 97 gold mentions

| Method | Precision | Recall | F1 |
|---|---|---|---|
| Naive substring on canonical names (original approach) | 0.419 | 0.691 | 0.521 |
| Word-boundary dictionary + alias normalisation | 0.862 | 0.969 | 0.913 |
| + case rules, section restrictions, overlap resolution, negation/aspiration | **0.969** | 0.959 | **0.964** |

Remaining errors are informative: "Go-getter" is still read as Go; negation scope crosses a comma ("never used TensorFlow, though I know PyTorch" drops PyTorch); "asynchronous processing" isn't mapped to Concurrency.

### B. Role classification: train on 420 synthetic profiles, test on 49 hand-written

| Model | 5-fold CV macro-F1 (synthetic) | Held-out accuracy (95% bootstrap CI) | Held-out macro-F1 |
|---|---|---|---|
| TF-IDF + Complement NB | 0.998 ± 0.005 | 0.980 (0.939–1.0) | 0.980 |
| TF-IDF + Logistic Regression | 1.000 ± 0.000 | 0.959 (0.898–1.0) | 0.960 |
| TF-IDF + Linear SVM | 0.998 ± 0.005 | 0.959 (0.898–1.0) | 0.960 |
| MiniLM + Logistic Regression | 0.995 ± 0.010 | 0.959 (0.898–1.0) | 0.959 |

Near-perfect in-distribution CV shows the template data is easy. The hand-written test set is the meaningful number, and its confidence intervals overlap for all models (49 examples; one error = 2 points). These results do not show the classifier generalises to real resumes. Validating that needs a labelled set of real, consented resumes.

### A & D. Matching methods and embedding models: 7 JDs × 14 resumes, relevance graded same role 2 / adjacent 1 / other 0

| Method (MiniLM) | MRR | nDCG@5 | P@2 | AUC |
|---|---|---|---|---|
| Keyword Jaccard | 1.000 | 0.948 | 1.000 | 1.000 |
| TF-IDF cosine | 1.000 | 0.970 | 1.000 | 1.000 |
| Whole-document embedding | 1.000 | 0.931 | 1.000 | 1.000 |
| Chunked requirement coverage | 1.000 | 0.951 | 0.929 | 0.982 |
| Hybrid compatibility score | 1.000 | 0.966 | 0.929 | 0.994 |

| Embedding model | Params | Dim | CPU throughput | Chunked AUC | Hybrid AUC |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (default) | 22.7M | 384 | 461 sent/s | 0.982 | 0.994 |
| bge-small-en-v1.5 | 33.4M | 384 | 219 sent/s | 0.804* | 1.000 |
| all-mpnet-base-v2 | 109.5M | 768 | 100 sent/s | 0.994 | 1.000 |

\* bge-small suffers from the calibration mismatch described in section 6.

**Interpretation.** This ranking set is too easy to separate the methods: even keyword overlap ranks almost perfectly, because role vocabularies differ strongly. The value of chunked matching is **explainability**: each requirement is paired with its supporting sentence. The results do not show better ranking. mpnet is no better than MiniLM here and is 4.6× slower and 5× larger, so MiniLM stays the default. A harder benchmark (same-role resumes of varying fit, human-graded) is the main open item.

## 11. Installation

Requirements: Python 3.10+ and Node 18+.

```bash
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS / Linux
pip install -r requirements-dev.txt
cp .env.example .env             # optionally set GEMINI_API_KEY
cd resume-frontend-v2 && npm install
```

The first run downloads the MiniLM model (~90 MB). The role classifier is trained automatically (about 1 s) if `models/role_classifier.joblib` doesn't exist. You can also train it explicitly with `python training/train_role_classifier.py`.

## 12. Running

```bash
uvicorn app.api:app --port 8000                    # backend; API docs at /docs
cd resume-frontend-v2 && npm run dev               # frontend at http://localhost:3000
```

If port 8000 is taken, run the backend on another port and point the dev proxy at it: `API_PROXY_TARGET=http://localhost:8001 npm run dev`.

```bash
python -m app.main --resume samples/sample_resume.txt --jd samples/sample_jd.txt --no-llm   # CLI
python -m pytest                                                                         # 65 tests
python evaluation/run_all.py [--rerun-ner]                                               # experiments (NER results are reused unless --rerun-ner)
python training/generate_synthetic_roles.py                                              # regenerate training data
```

### API

`POST /api/analyze` takes multipart form data: `file` (PDF, required), `jd_text` (optional, at most 15,000 characters) and `use_llm` (bool). It returns quality, skills, role, job_match, interview_questions and llm, as typed in `app/schemas.py`. Invalid uploads return HTTP 422 with a message. `GET /api/health` reports model and LLM status.

### Deployment notes

Nothing here depends on a particular host. The backend is a single stateless FastAPI process, and the frontend is a static Vite build.

**Backend**
- Start command: `./run_backend_prod.sh`, which runs `uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`. Use one worker: every worker loads its own copy of the models.
- On Linux hosts, install the CPU-only PyTorch build first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `pip install -r requirements.txt`). Otherwise pip pulls the CUDA build, which is several GB.
- Environment variables are listed in `.env.example`. In production set `CORS_ORIGINS` to the frontend's URL and set `GEMINI_API_KEY` as a host secret, never in the repository.
- Health check: `GET /api/health`.

**Docker**
- The root `Dockerfile` builds the dashboard and serves it from FastAPI, so one container hosts the whole app on one URL. At build time it installs CPU-only PyTorch, downloads MiniLM, trains the role classifier and fetches the skill NER from [bunny2705/resume-skill-ner](https://huggingface.co/bunny2705/resume-skill-ner).
- `render.yaml` deploys it to Render's free plan with the skill NER switched off and single-threaded inference to keep memory down.

**Frontend**
- `npm run build` produces `resume-frontend-v2/dist/`, which any static host can serve.
- Set `VITE_API_BASE` at build time to the backend URL (for example `https://api.example.com`). If you leave it empty, requests go to the same origin under `/api`.

**Models and memory (measured locally on CPU)**

| Configuration | Peak memory | Model load at startup | Warm request |
|---|---|---|---|
| All models (MiniLM + role classifier + skill NER) | ~800 MB | ~6 s | ~0.4–1 s |
| `USE_SKILL_NER=false` | ~525 MB | ~5 s | ~0.1–0.6 s |

- `models/` is gitignored, so a fresh deployment has no trained artifacts:
  - The role classifier retrains itself from `datasets/` on first start, in about 1 s.
  - The skill NER (260 MB) is simply skipped if `models/skill_ner/` is missing. The app logs this and every score stays identical. To enable it, copy the folder to the host or train it as a build step (about 12 minutes on CPU).
- MiniLM (~90 MB) is downloaded from Hugging Face on the first start. To avoid repeating that on every cold start, download it during the build or keep `HF_HOME` on a persistent disk.
- `PRELOAD_MODELS=true` loads everything at startup. Health checks then pass only once the models are ready, which suits hosts with startup probes. On free tiers that sleep when idle, expect the first request after waking to take 10–20 s.
- Free tiers with 512 MB of RAM are too small with the NER enabled and borderline without it. Plan for 1 GB.

## 13. Limitations

- **Data.** The role classifier is trained on synthetic data and evaluated on 49 hand-written profiles. Real-world accuracy is unknown.
- **Taxonomy coverage.** Skills outside the 142-entry taxonomy are surfaced by the NER model but not scored. The NER is trained on synthetic sentences only. Extraction is English-only.
- **PDF parsing.** Complex multi-column layouts, tables and image-based PDFs may extract poorly; scanned PDFs are rejected, not OCR'd.
- **Heuristic scores.** Weights are reasoned defaults, not learned from hiring outcomes. No labelled outcome data exists to learn them from.
- **Calibration.** Similarity thresholds are tuned to MiniLM, and the matching benchmark is small and easy.
- **Context rules.** Negation and aspiration rules are pattern-based and miss some scopes (see the Experiment C errors).
- **LLM.** Gemini output is constrained and filtered, but its recommendations are suggestions, not verified facts.

## 14. Future improvements

- A harder matching benchmark with human-graded fit within the same role, then learning the compatibility weights (for example, ordinal regression) instead of hand-setting them.
- Fine-tuning a cross-encoder or a small bi-encoder on resume/JD pairs, and calibrating similarities with isotonic regression on labelled pairs.
- A spaCy dependency-based negation scope, and NER training data from real annotated resumes to tighten span boundaries.
- A layout-aware PDF parser for multi-column resumes.
