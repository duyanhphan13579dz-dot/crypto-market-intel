"""FastAPI application factory for Local Crypto Market Intelligence."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import Settings, configure_logging, load_settings
from app.reporting.service import IntelligenceService
from app.web.routes import create_router

WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(
    settings: Settings | None = None,
    service: IntelligenceService | None = None,
) -> FastAPI:
    """Create the Local Web App without triggering any background scan on startup."""
    configure_logging()
    app_settings = settings or load_settings()
    app_service = service or IntelligenceService(app_settings)

    app = FastAPI(
        title="Local Crypto Market Intelligence",
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.state.settings = app_settings
    app.state.service = app_service

    static_dir = WEB_DIR / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    app.include_router(create_router(app_service))
    return app


app = create_app()
