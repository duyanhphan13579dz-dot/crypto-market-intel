"""FastAPI HTML & JSON API routes backed by the shared IntelligenceService."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.processing.classifier import VALID_CATEGORIES
from app.reporting.service import IntelligenceService

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class ScanRequest(BaseModel):
    dry_run: bool = False
    mock: bool = False
    retry_failed: bool = False
    source_ids: list[str] | None = None


def create_router(service: IntelligenceService) -> APIRouter:
    router = APIRouter()

    # ------------------------------------------------------------------
    # HTML Views
    # ------------------------------------------------------------------
    @router.get("/", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        stats = service.repo.get_dashboard_stats()
        diag = service.run_doctor()
        sources = diag["sources"]
        enabled_count = sum(1 for s in sources if s["enabled"])
        disabled_count = len(sources) - enabled_count
        ready_count = sum(1 for s in sources if s["status"] == "ready")
        latest_report = service.repo.get_latest_report()

        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "active_nav": "dashboard",
                "stats": stats,
                "latest_run": stats["latest_run"],
                "latest_report": latest_report,
                "sources": sources,
                "enabled_count": enabled_count,
                "disabled_count": disabled_count,
                "ready_count": ready_count,
                "has_gemini_key": bool(service.settings.gemini_api_key),
                "gemini_model": service.settings.gemini_model,
                "nlp_engine": service.settings.nlp_engine,
                "active_run_id": service.active_run_id,
            },
        )

    @router.get("/reports", response_class=HTMLResponse)
    def latest_report_page(
        request: Request,
        run_id: str | None = Query(default=None),
        tier: str | None = Query(default=None),
        category: str | None = Query(default=None),
        asset: str | None = Query(default=None),
        source_id: str | None = Query(default=None),
    ) -> HTMLResponse:
        return _render_report_page(
            request=request,
            service=service,
            run_id=run_id,
            tier=tier,
            category=category,
            asset=asset,
            source_id=source_id,
        )

    @router.get("/reports/{run_id}", response_class=HTMLResponse)
    def report_by_run_page(
        request: Request,
        run_id: str,
        tier: str | None = Query(default=None),
        category: str | None = Query(default=None),
        asset: str | None = Query(default=None),
        source_id: str | None = Query(default=None),
    ) -> HTMLResponse:
        return _render_report_page(
            request=request,
            service=service,
            run_id=run_id,
            tier=tier,
            category=category,
            asset=asset,
            source_id=source_id,
        )

    @router.get("/history", response_class=HTMLResponse)
    def history_page(request: Request) -> HTMLResponse:
        runs = service.repo.list_scan_runs(limit=50)
        report_run_ids = {r.run_id for r in service.repo.list_reports(limit=100)}
        return templates.TemplateResponse(
            request=request,
            name="history.html",
            context={
                "active_nav": "history",
                "runs": runs,
                "report_run_ids": report_run_ids,
            },
        )

    @router.get("/articles", response_class=HTMLResponse)
    def articles_page(
        request: Request,
        run_id: str | None = Query(default=None),
        source_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        category: str | None = Query(default=None),
        asset: str | None = Query(default=None),
    ) -> HTMLResponse:
        articles = service.repo.list_articles(
            run_id=run_id or None,
            source_id=source_id or None,
            status=status or None,
            category=category or None,
            asset=asset or None,
            limit=120,
        )
        runs = service.repo.list_scan_runs(limit=30)
        sources = service.get_sources()
        return templates.TemplateResponse(
            request=request,
            name="articles.html",
            context={
                "active_nav": "articles",
                "articles": articles,
                "runs": runs,
                "sources": sources,
                "categories": VALID_CATEGORIES,
                "filters": {
                    "run_id": run_id or "",
                    "source_id": source_id or "",
                    "status": status or "",
                    "category": category or "",
                    "asset": asset or "",
                },
            },
        )

    @router.get("/articles/{article_id}", response_class=HTMLResponse)
    def article_detail_page(request: Request, article_id: int) -> HTMLResponse:
        detail = service.repo.get_article_detail(article_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Không tìm thấy bài viết.")
        return templates.TemplateResponse(
            request=request,
            name="article_detail.html",
            context={
                "active_nav": "articles",
                "article": detail["article"],
                "classification": detail["classification"],
                "analysis": detail["analysis"],
            },
        )

    @router.get("/config", response_class=HTMLResponse)
    def config_page(request: Request) -> HTMLResponse:
        diag = service.run_doctor()
        return templates.TemplateResponse(
            request=request,
            name="config.html",
            context={
                "active_nav": "config",
                "checks": diag["checks"],
                "sources": diag["sources"],
                "config_summary": diag["config_summary"],
            },
        )

    # ------------------------------------------------------------------
    # JSON APIs
    # ------------------------------------------------------------------
    @router.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "active_run_id": service.active_run_id,
            "has_gemini_key": bool(service.settings.gemini_api_key),
        }

    @router.post("/api/scans")
    def api_trigger_scan(payload: ScanRequest) -> JSONResponse:
        source_filter = set(payload.source_ids) if payload.source_ids else None
        run_id, err = service.start_background_scan(
            trigger_source="web",
            dry_run=payload.dry_run,
            mock_ai=payload.mock,
            retry_failed=payload.retry_failed,
            source_ids=source_filter,
        )
        if err:
            return JSONResponse({"ok": False, "error": err}, status_code=409)
        return JSONResponse({"ok": True, "run_id": run_id}, status_code=202)

    @router.get("/api/scans/{run_id}")
    def api_scan_status(run_id: str) -> JSONResponse:
        run = service.repo.get_scan_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Không tìm thấy lượt quét.")
        report = service.repo.get_report_by_run_id(run_id)
        return JSONResponse(
            {
                "id": run.id,
                "status": run.status,
                "mode": run.mode,
                "trigger_source": run.trigger_source,
                "started_at": run.started_at,
                "finished_at": run.finished_at,
                "sources_attempted": run.sources_attempted,
                "sources_succeeded": run.sources_succeeded,
                "sources_failed": run.sources_failed,
                "articles_fetched": run.articles_fetched,
                "articles_new": run.articles_new,
                "articles_duplicate": run.articles_duplicate,
                "articles_filtered": run.articles_filtered,
                "articles_analyzed": run.articles_analyzed,
                "articles_failed": run.articles_failed,
                "error_summary": run.error_summary,
                "source_results": run.source_results,
                "progress_steps": run.progress_steps,
                "has_report": report is not None,
                "report_url": f"/reports/{run.id}" if report else None,
            }
        )

    @router.post("/api/articles/{article_id}/reanalyze")
    def api_toggle_reanalyze(article_id: int) -> RedirectResponse:
        art = service.repo.get_article(article_id)
        if not art:
            raise HTTPException(status_code=404, detail="Không tìm thấy bài viết.")
        service.repo.mark_manual_reanalyze(article_id, flag=not art.manual_reanalyze)
        return RedirectResponse(url=f"/articles/{article_id}", status_code=303)

    return router


def _render_report_page(
    *,
    request: Request,
    service: IntelligenceService,
    run_id: str | None,
    tier: str | None,
    category: str | None,
    asset: str | None,
    source_id: str | None,
) -> HTMLResponse:
    tier_int: int | None = None
    if tier and tier.isdigit() and int(tier) in (1, 2, 3):
        tier_int = int(tier)

    all_reports = service.repo.list_reports(limit=40)
    enriched = service.get_enriched_report(
        run_id=run_id or None,
        tier_filter=tier_int,
        category_filter=category or None,
        asset_filter=asset or None,
        source_filter=source_id or None,
    )

    return templates.TemplateResponse(
        request=request,
        name="report.html",
        context={
            "active_nav": "reports",
            "enriched": enriched,
            "all_reports": all_reports,
            "requested_run_id": run_id,
            "filters": {
                "tier": tier or "",
                "category": category or "",
                "asset": asset or "",
                "source_id": source_id or "",
            },
        },
    )
