FROM node:20-slim AS frontend
WORKDIR /build
COPY resume-frontend-v2/package.json resume-frontend-v2/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY resume-frontend-v2/ ./
RUN npm run build

FROM python:3.12-slim
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    FRONTEND_DIST=/home/user/app/static \
    CORS_ORIGINS="" \
    PORT=7860
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --user -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user datasets ./datasets
COPY --chown=user training ./training
COPY --chown=user run_backend_prod.sh .
COPY --chown=user --from=frontend /build/dist ./static

ARG SKILL_NER_REPO=bunny2705/resume-skill-ner
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && python training/train_role_classifier.py \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('${SKILL_NER_REPO}', local_dir='models/skill_ner')"

EXPOSE 7860
CMD ["sh", "run_backend_prod.sh"]
