(function () {
  const btn = document.getElementById("scan-trigger-btn");
  if (!btn) return;

  const dryRunBox = document.getElementById("opt-dry-run");
  const mockBox = document.getElementById("opt-mock");
  const retryBox = document.getElementById("opt-retry-failed");
  const panel = document.getElementById("scan-progress-panel");
  const statusEl = document.getElementById("scan-live-status");
  const logEl = document.getElementById("scan-progress-log");
  const resultBox = document.getElementById("scan-result-summary");
  const sourceErrorsEl = document.getElementById("scan-source-errors");

  let pollTimer = null;

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderStatus(data) {
    panel.style.display = "block";
    statusEl.textContent = `Run ${data.id} — Trạng thái: ${data.status} (${data.mode})`;

    if (Array.isArray(data.progress_steps)) {
      logEl.innerHTML = data.progress_steps
        .map((step) => {
          const cls =
            step.level === "error"
              ? "log-error"
              : step.level === "warning"
              ? "log-warning"
              : "log-info";
          return `<div class="log-line ${cls}">[${escapeHtml(step.step.toUpperCase())}] ${escapeHtml(step.detail)}</div>`;
        })
        .join("");
      logEl.scrollTop = logEl.scrollHeight;
    }

    const failedSources = (data.source_results || []).filter(
      (s) => s.status === "error" || s.status === "missing_credentials" || s.status === "unsupported"
    );
    if (failedSources.length > 0) {
      sourceErrorsEl.style.display = "block";
      sourceErrorsEl.innerHTML =
        "<strong>Trạng thái nguồn có lưu ý / lỗi:</strong><ul>" +
        failedSources
          .map(
            (s) =>
              `<li><code>${escapeHtml(s.source_name)}</code> [${escapeHtml(s.status)}]: ${escapeHtml(
                s.error || s.message
              )}</li>`
          )
          .join("") +
        "</ul>";
    } else {
      sourceErrorsEl.style.display = "none";
    }

    if (data.status !== "running") {
      clearInterval(pollTimer);
      pollTimer = null;
      btn.disabled = false;
      btn.textContent = "Quét tin mới nhất";

      let html = `Thu thập: <strong>${data.articles_fetched}</strong> | Mới: <strong>${data.articles_new}</strong> | Trùng: <strong>${data.articles_duplicate}</strong> | Lọc nhiễu: <strong>${data.articles_filtered}</strong> | Phân tích: <strong>${data.articles_analyzed}</strong>`;
      if (data.error_summary) {
        html += `<div style="margin-top:8px;color:#fca5a5;">Lỗi: ${escapeHtml(data.error_summary)}</div>`;
      }
      if (data.has_report && data.report_url) {
        html += `<div style="margin-top:10px;"><a class="btn btn-primary" href="${escapeHtml(
          data.report_url
        )}">Mở báo cáo vừa tạo</a></div>`;
      } else if (data.status === "no_new_articles") {
        html += `<div style="margin-top:8px;color:#fde68a;">Không có tin mới đủ điều kiện phân tích. Gemini API không bị gọi lại.</div>`;
      }
      resultBox.innerHTML = html;
      resultBox.style.display = "block";
    }
  }

  async function pollScan(runId) {
    try {
      const resp = await fetch(`/api/scans/${encodeURIComponent(runId)}`);
      if (!resp.ok) return;
      const data = await resp.json();
      renderStatus(data);
    } catch (err) {
      statusEl.textContent = `Lỗi kết nối khi theo dõi tiến trình: ${err.message}`;
    }
  }

  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "Đang quét tin...";
    panel.style.display = "block";
    resultBox.style.display = "none";
    sourceErrorsEl.style.display = "none";
    logEl.innerHTML = '<div class="log-line log-info">Đang gửi yêu cầu quét thủ công...</div>';

    try {
      const resp = await fetch("/api/scans", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dry_run: Boolean(dryRunBox && dryRunBox.checked),
          mock: Boolean(mockBox && mockBox.checked),
          retry_failed: Boolean(retryBox && retryBox.checked),
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        statusEl.textContent = data.error || "Không thể bắt đầu lượt quét.";
        btn.disabled = false;
        btn.textContent = "Quét tin mới nhất";
        return;
      }
      await pollScan(data.run_id);
      pollTimer = setInterval(() => pollScan(data.run_id), 1000);
    } catch (err) {
      statusEl.textContent = `Lỗi gửi yêu cầu: ${err.message}`;
      btn.disabled = false;
      btn.textContent = "Quét tin mới nhất";
    }
  });

  // If a scan was already triggered and is still running when page reloaded, resume polling
  const activeRunId = btn.dataset.activeRunId;
  if (activeRunId) {
    btn.disabled = true;
    btn.textContent = "Đang quét tin...";
    pollScan(activeRunId);
    pollTimer = setInterval(() => pollScan(activeRunId), 1000);
  }
})();
