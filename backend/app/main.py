"""
app/main.py
===========
FastAPI application entry point.
Registers all routers, configures CORS, and initialises the database on startup.
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.models.database import init_db

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    os.makedirs(settings.upload_dir, exist_ok=True)
    await init_db()
    logger.info("Database initialised")
    yield
    # Shutdown
    logger.info("Shutting down")


# ── App instance ──────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "An Intelligent System for Detecting Statistical Anomalies in Public Datasets. "
        "All outputs are review leads for human auditors — this system does not produce fraud verdicts."
    ),
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routers (imported lazily to avoid circular imports at module load) ─────────

from app.api.routes_sessions import router as sessions_router
from app.api.routes_pipeline import router as pipeline_router
from app.api.routes_results import router as results_router
from app.api.routes_export import router as export_router

app.include_router(sessions_router, prefix="/api/sessions", tags=["Sessions"])
app.include_router(pipeline_router, prefix="/api/sessions", tags=["Pipeline"])
app.include_router(results_router, prefix="/api/sessions", tags=["Results"])
app.include_router(export_router, prefix="/api/sessions", tags=["Export"])


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "llm_provider": settings.effective_llm_provider,
    }


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "Anomaly Detection System API",
        "docs": "/docs",
        "health": "/health",
    }
