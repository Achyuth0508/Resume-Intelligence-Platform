import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.nlp.pdf_extraction import DocumentError, extract_text_from_pdf_bytes, validate_pdf_bytes
from app.pipeline import AnalysisService
from app.schemas import AnalysisResponse, HealthResponse

VERSION = "3.0.0"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("resume_intelligence")


def create_app(service: AnalysisService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or AnalysisService(settings)
        if service is None and settings.preload_models:
            await run_in_threadpool(app.state.service.warm_up)
        yield

    app = FastAPI(title="Resume Intelligence API", version=VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(DocumentError)
    async def document_error_handler(_: Request, exc: DocumentError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/api/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        svc: AnalysisService = request.app.state.service
        return HealthResponse(
            status="ok",
            version=VERSION,
            embedding_model=settings.embedding_model,
            embedding_model_loaded=svc.embedder_loaded,
            role_model=settings.role_classifier,
            llm_configured=svc.insights.enabled,
            taxonomy_size=len(svc.taxonomy),
        )

    @app.post("/api/analyze", response_model=AnalysisResponse)
    async def analyze(
        request: Request,
        file: UploadFile = File(...),
        jd_text: str | None = Form(default=None),
        use_llm: bool = Form(default=True),
    ) -> AnalysisResponse:
        if jd_text and len(jd_text) > settings.max_jd_chars:
            raise HTTPException(status_code=422, detail=f"The job description exceeds {settings.max_jd_chars} characters.")
        data = await file.read(settings.max_upload_bytes + 1)
        validate_pdf_bytes(data, settings.max_upload_bytes)
        text = await run_in_threadpool(extract_text_from_pdf_bytes, data, settings.max_pdf_pages)
        svc: AnalysisService = request.app.state.service
        try:
            result = await run_in_threadpool(svc.analyze, text, jd_text, use_llm)
        except Exception:
            logger.exception("Analysis failed")
            raise HTTPException(status_code=500, detail="Analysis failed due to an internal error.")
        logger.info("Analysed resume (%d chars, jd=%s) in %d ms", len(text), bool(jd_text), result.meta.processing_ms)
        return result

    if settings.frontend_dist and Path(settings.frontend_dist, "index.html").is_file():
        app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="frontend")

    return app


app = create_app()
