---
title: Resume Intelligence Platform
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Explainable resume analysis with NLP, embeddings and ML
---

# Resume Intelligence Platform

Upload a PDF resume, optionally paste a job description, and get:

- a resume quality score with the reasons behind each component
- skills extracted with evidence levels (used in projects or experience vs. only listed)
- semantic matching of each job requirement to the best supporting resume sentence
- role prediction from a trained TF-IDF + logistic regression classifier
- additional skills discovered by a fine-tuned DistilBERT NER model

Resumes are processed in memory and never stored. Scores are explainable heuristics, not an official ATS score.

Source code, methodology and evaluation results: https://github.com/Achyuth0508/Resume-Intelligence-Platform
