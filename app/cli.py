"""Command-line interface for Local Crypto Market Intelligence.

Commands:
    python -m app.cli scan [--dry-run] [--mock] [--retry-failed] [--source SOURCE_ID]
    python -m app.cli serve [--host 127.0.0.1] [--port 8000] [--open]
    python -m app.cli history [--limit 20]
    python -m app.cli report [RUN_ID]
    python -m app.cli doctor
    python -m app.cli reanalyze ARTICLE_ID
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from typing import Sequence

import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.config import configure_logging, load_settings
from app.reporting.service import IntelligenceService, render_markdown_report
from app.main import create_app

console = Console()


def _cmd_scan(args: argparse.Namespace, service: IntelligenceService) -> int:
    source_filter = set(args.source) if args.source else None

    def _on_progress(step: str, detail: str, level: str) -> None:
        style = {"error": "red", "warning": "yellow", "info": "cyan"}.get(level, "white")
        console.print(f"[{style}][{step.upper()}][/{style}] {detail}")

    console.print(
        Panel.fit(
            "Local Crypto Market Intelligence — Quét thủ công theo yêu cầu",
            style="bold blue",
        )
    )

    outcome = service.run_scan(
        trigger_source="cli",
        dry_run=bool(args.dry_run),
        mock_ai=bool(args.mock),
        retry_failed=bool(args.retry_failed),
        source_ids=source_filter,
        progress_hook=_on_progress,
    )
    run = outcome.run

    summary_table = Table(title=f"Kết quả lượt quét {run.id}", show_header=True)
    summary_table.add_column("Chỉ số", style="bold")
    summary_table.add_column("Giá trị")
    summary_table.add_row("Trạng thái", run.status)
    summary_table.add_row("Chế độ", run.mode)
    summary_table.add_row("Nguồn (thành công / lỗi / thử)", f"{run.sources_succeeded} / {run.sources_failed} / {run.sources_attempted}")
    summary_table.add_row("Tổng bài thu thập", str(run.articles_fetched))
    summary_table.add_row("Bài mới lưu SQLite", str(run.articles_new))
    summary_table.add_row("Bài trùng bị bỏ qua", str(run.articles_duplicate))
    summary_table.add_row("Bài bị lọc spam/nhiễu", str(run.articles_filtered))
    summary_table.add_row("Bài đã phân tích", str(run.articles_analyzed))
    summary_table.add_row("Bài lỗi phân tích", str(run.articles_failed))
    if run.error_summary:
        summary_table.add_row("Ghi chú lỗi", run.error_summary)
    console.print(summary_table)

    if outcome.report:
        console.print(
            Panel(
                outcome.report.executive_summary,
                title=f"Tóm tắt điều hành ({outcome.report.model_used} | {outcome.report.mode})",
                border_style="green",
            )
        )
        if outcome.report.markdown_path:
            console.print(f"[green]Đã xuất báo cáo Markdown:[/green] {outcome.report.markdown_path}")
        return 0

    if outcome.error_message:
        console.print(f"[bold red]Lỗi:[/bold red] {outcome.error_message}")
        return 1

    return 0


def _cmd_serve(args: argparse.Namespace, service: IntelligenceService) -> int:
    host = args.host or service.settings.app_host
    port = args.port or service.settings.app_port
    url = f"http://{host}:{port}"
    console.print(
        Panel.fit(
            f"Local Web App đang khởi động tại [bold cyan]{url}[/bold cyan]\n"
            "Hệ thống KHÔNG tự động quét tin khi khởi động.\n"
            "Hãy mở trình duyệt và nhấn nút 'Quét tin mới nhất' khi bạn muốn thu thập dữ liệu.",
            title="Local Crypto Market Intelligence",
            border_style="blue",
        )
    )
    if args.open:
        webbrowser.open(url)

    app = create_app(settings=service.settings, service=service)
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def _cmd_history(args: argparse.Namespace, service: IntelligenceService) -> int:
    runs = service.repo.list_scan_runs(limit=args.limit)
    if not runs:
        console.print("[yellow]Chưa có lịch sử lượt quét nào. Hãy chạy 'python -m app.cli scan'.[/yellow]")
        return 0

    table = Table(title=f"Lịch sử {len(runs)} lượt quét gần nhất")
    table.add_column("Run ID", style="cyan")
    table.add_column("Thời gian (UTC)")
    table.add_column("Nguồn kích hoạt")
    table.add_column("Chế độ")
    table.add_column("Trạng thái")
    table.add_column("Thu thập", justify="right")
    table.add_column("Mới", justify="right")
    table.add_column("Trùng", justify="right")
    table.add_column("Phân tích", justify="right")
    table.add_column("Báo cáo")

    for run in runs:
        rep = service.repo.get_report_by_run_id(run.id)
        table.add_row(
            run.id,
            run.started_at,
            run.trigger_source,
            run.mode,
            run.status,
            str(run.articles_fetched),
            str(run.articles_new),
            str(run.articles_duplicate),
            str(run.articles_analyzed),
            "Có" if rep else "-",
        )
    console.print(table)
    return 0


def _cmd_report(args: argparse.Namespace, service: IntelligenceService) -> int:
    enriched = service.get_enriched_report(run_id=args.run_id)
    if not enriched:
        console.print("[yellow]Không tìm thấy báo cáo nào trong cơ sở dữ liệu.[/yellow]")
        return 1

    from app.analysis.schemas import MarketIntelligenceReport

    rep_model = MarketIntelligenceReport.model_validate(enriched["data"])
    md = render_markdown_report(rep_model, enriched["run"], enriched["articles_by_id"])
    console.print(md)
    return 0


def _cmd_doctor(args: argparse.Namespace, service: IntelligenceService) -> int:
    diag = service.run_doctor()
    table = Table(title="Kiểm tra hệ thống (Doctor)")
    table.add_column("Hạng mục", style="bold")
    table.add_column("Trạng thái")
    table.add_column("Chi tiết")

    for item in diag["checks"]:
        color = {"ok": "green", "warning": "yellow", "error": "red"}.get(item["status"], "white")
        table.add_row(item["name"], f"[{color}]{item['status'].upper()}[/{color}]", item["detail"])
    console.print(table)

    src_table = Table(title="Trạng thái các nguồn dữ liệu (config/sources.yaml)")
    src_table.add_column("ID", style="cyan")
    src_table.add_column("Tên nguồn")
    src_table.add_column("Connector")
    src_table.add_column("Bật")
    src_table.add_column("Trạng thái")
    src_table.add_column("Ghi chú")

    for src in diag["sources"]:
        color = {
            "ready": "green",
            "disabled": "dim",
            "missing_credentials": "yellow",
            "unsupported": "magenta",
        }.get(src["status"], "white")
        src_table.add_row(
            src["id"],
            src["name"],
            src["connector"],
            "Có" if src["enabled"] else "Không",
            f"[{color}]{src['status']}[/{color}]",
            src["note"],
        )
    console.print(src_table)
    return 0


def _cmd_start(args: argparse.Namespace, service: IntelligenceService) -> int:
    """Unified one-command launcher: doctor check, optional manual scan, then serve Web UI."""
    _cmd_doctor(args, service)
    if args.scan or args.mock or args.dry_run:
        scan_args = argparse.Namespace(
            dry_run=bool(args.dry_run),
            mock=bool(args.mock),
            retry_failed=bool(args.retry_failed),
            source=args.source,
        )
        _cmd_scan(scan_args, service)

    serve_args = argparse.Namespace(
        host=args.host,
        port=args.port,
        open=not bool(args.no_browser),
    )
    return _cmd_serve(serve_args, service)


def _cmd_reanalyze(args: argparse.Namespace, service: IntelligenceService) -> int:
    ok = service.repo.mark_manual_reanalyze(args.article_id, flag=not args.clear)
    if not ok:
        console.print(f"[red]Không tìm thấy bài viết ID={args.article_id}.[/red]")
        return 1
    action = "Đã bỏ đánh dấu" if args.clear else "Đã đánh dấu phân tích lại ở lượt quét kế tiếp"
    console.print(f"[green]{action}[/green] cho bài viết ID={args.article_id}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Local Crypto Market Intelligence CLI (manual-trigger only).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_scan = subparsers.add_parser("scan", help="Quét tin mới thủ công và phân tích bằng Gemini")
    p_scan.add_argument("--dry-run", action="store_true", help="Thu thập, dedup và phân loại NLP nhưng KHÔNG gọi Gemini")
    p_scan.add_argument("--mock", action="store_true", help="Chạy chế độ mô phỏng ngoại tuyến để kiểm thử không tốn Gemini API")
    p_scan.add_argument("--retry-failed", action="store_true", help="Thử phân tích lại các bài từng lỗi ở lượt trước")
    p_scan.add_argument("--source", action="append", help="Chỉ quét một hoặc nhiều source ID cụ thể")

    p_serve = subparsers.add_parser("serve", help="Khởi động giao diện Local Web App (không tự quét tin)")
    p_serve.add_argument("--host", default=None, help="Host bind (mặc định 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Port bind (mặc định 8000)")
    p_serve.add_argument("--open", action="store_true", help="Tự mở trình duyệt tới URL localhost")

    p_hist = subparsers.add_parser("history", help="Xem lịch sử các lượt quét")
    p_hist.add_argument("--limit", type=int, default=20, help="Số lượt quét gần nhất hiển thị")

    p_rep = subparsers.add_parser("report", help="In báo cáo Markdown của lượt quét mới nhất hoặc theo Run ID")
    p_rep.add_argument("run_id", nargs="?", default=None, help="Run ID cần xem (bỏ trống để xem mới nhất)")

    subparsers.add_parser("doctor", help="Kiểm tra cấu hình, nguồn dữ liệu, SQLite và API key")

    p_start = subparsers.add_parser(
        "start",
        help="Lệnh gom 1 bước: kiểm tra hệ thống (doctor), tùy chọn quét thủ công và mở Local Web App",
    )
    p_start.add_argument("--scan", action="store_true", help="Chạy 1 lượt quét thủ công trước khi mở Web UI")
    p_start.add_argument("--mock", action="store_true", help="Chạy 1 lượt quét chế độ mock trước khi mở Web UI")
    p_start.add_argument("--dry-run", action="store_true", help="Chạy 1 lượt dry-run trước khi mở Web UI")
    p_start.add_argument("--retry-failed", action="store_true", help="Kèm thử phân tích lại các bài từng lỗi")
    p_start.add_argument("--source", action="append", help="Chỉ quét một hoặc nhiều source ID cụ thể")
    p_start.add_argument("--host", default=None, help="Host bind (mặc định 127.0.0.1)")
    p_start.add_argument("--port", type=int, default=None, help="Port bind (mặc định 8000)")
    p_start.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt")

    p_re = subparsers.add_parser("reanalyze", help="Đánh dấu thủ công một bài viết để phân tích lại ở lượt quét tới")
    p_re.add_argument("article_id", type=int, help="ID nội bộ của bài viết trong SQLite")
    p_re.add_argument("--clear", action="store_true", help="Hủy đánh dấu phân tích lại")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_settings()
    service = IntelligenceService(settings)

    handlers = {
        "start": _cmd_start,
        "scan": _cmd_scan,
        "serve": _cmd_serve,
        "history": _cmd_history,
        "report": _cmd_report,
        "doctor": _cmd_doctor,
        "reanalyze": _cmd_reanalyze,
    }
    return handlers[args.command](args, service)


if __name__ == "__main__":
    sys.exit(main())
