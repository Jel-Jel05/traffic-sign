/* Run page: explicit-subset batch execution, compact result grid and detail view. */

import { postJson } from "./api.js";
import {
  state,
  emptyBatch,
  selectedImages,
  datasetImage,
  selectionKey,
  pipelinePayload,
  validatePipeline,
  notify,
} from "./state.js";
import {
  renderManifestDetail,
  bindComparison,
  finalOutput,
  imageStages,
} from "./results.js";
import { drawAllCharts } from "./charts.js";
import {
  $,
  esc,
  fmtMs,
  fmtDate,
  datasetUrl,
  toast,
  downloadText,
  statusBadge,
  emptyState,
} from "./ui.js";

function rootPath() {
  return state.dataset.index?.root || state.dataset.root || "";
}

function makeEntry(image) {
  return {
    rel: image.rel,
    name: image.name,
    class_id: image.class_id,
    class_name: image.class_name,
    size: image.size,
    status: "ready",
    manifest: null,
    error: null,
    started: null,
    duration: null,
  };
}

function entriesForSelection() {
  return selectedImages().map(makeEntry);
}

function syncBatchPreview() {
  const batch = state.batch;
  if (batch.running) return;
  const key = selectionKey();
  if (batch.selectionKey !== key) {
    batch.id = null;
    batch.entries = entriesForSelection();
    batch.selectionKey = key;
    batch.detailRel = null;
    batch.compareStage = null;
    batch.startedAt = null;
    batch.finishedAt = null;
    batch.error = null;
  } else if (!batch.entries.length && state.selected.size) {
    batch.entries = entriesForSelection();
  }
}

function computeSummary() {
  const entries = state.batch.entries || [];
  const success = entries.filter((entry) => entry.status === "success").length;
  const errors = entries.filter((entry) => entry.status === "error").length;
  const completed = entries.filter((entry) => ["success", "error"].includes(entry.status)).length;
  const totalMs = entries.reduce(
    (sum, entry) => sum + Number(entry.manifest?.summary?.total_ms || 0),
    0,
  );
  return { total: entries.length, success, errors, completed, totalMs };
}

function batchProgress() {
  const summary = computeSummary();
  return summary.total ? Math.round((summary.completed / summary.total) * 100) : 0;
}

function renderActions() {
  const actions = $("#pageActions");
  if (!actions) return;
  const count = state.selected.size;
  const batch = state.batch;
  if (batch.detailRel) {
    const entry = batch.entries.find((item) => item.rel === batch.detailRel);
    actions.innerHTML = `
      <button class="btn btn-secondary btn-small" type="button" id="runBack">← Back to grid</button>
      ${entry ? `<button class="btn btn-secondary btn-small" type="button" id="runRetryOne" ${batch.running ? "disabled" : ""}>Rerun this image</button>` : ""}
      ${entry?.manifest ? `<button class="btn btn-ghost btn-small" type="button" id="runExportOne">Export result</button>` : ""}`;
    $("#runBack")?.addEventListener("click", () => {
      batch.detailRel = null;
      renderCurrent();
    });
    $("#runRetryOne")?.addEventListener("click", () => startBatch("single", entry.rel));
    $("#runExportOne")?.addEventListener("click", () => {
      downloadText(
        `result-${entry.rel.replace(/[^\w.-]+/g, "_")}.json`,
        JSON.stringify(entry.manifest, null, 2),
      );
    });
    return;
  }

  actions.innerHTML = `
    ${batch.running ? `<button class="btn btn-danger" type="button" id="runStop">Stop after current</button>` : ""}
    <span class="topbar-stat"><strong>${count}</strong> selected</span>
    <button class="btn btn-primary" type="button" id="runStart" ${count && !batch.running ? "" : "disabled"}>
      Run selected${count ? ` (${count})` : ""}
    </button>`;
  $("#runStart")?.addEventListener("click", () => startBatch("selected"));
  $("#runStop")?.addEventListener("click", () => {
    batch.stopRequested = true;
    toast("The batch will stop after the current image.", "info");
    renderCurrent();
  });
}

function renderProgressPanel() {
  const summary = computeSummary();
  const batch = state.batch;
  const running = batch.running;
  const progress = batchProgress();
  const elapsed = batch.startedAt
    ? (batch.finishedAt || Date.now()) - batch.startedAt
    : 0;
  return `<section class="panel batch-panel">
    <div class="batch-head">
      <div>
        <h2>${running ? "Running selected images" : summary.completed ? "Batch complete" : "Ready to run"}</h2>
        <p class="panel-lede">${summary.total
          ? `${summary.total} image${summary.total === 1 ? "" : "s"} selected · only these images run`
          : "Select images in Setup, then run the designed pipeline over exactly that subset."}</p>
      </div>
      <div class="batch-actions">
        ${running ? `<span class="badge badge-info">processing ${summary.completed + 1 > summary.total ? summary.total : summary.completed + 1}/${summary.total}</span>` : summary.completed ? `<span class="badge badge-ok">${summary.completed}/${summary.total} done</span>` : `<span class="badge badge-neutral">${summary.total} queued</span>`}
        ${batch.stopRequested ? `<span class="badge badge-warn">stop requested</span>` : ""}
      </div>
    </div>
    <div class="progress-track"><div class="progress-fill" style="width:${progress}%"></div></div>
    <div class="batch-stats">
      <div class="summary-card"><div class="k">Selected</div><div class="v">${summary.total}</div></div>
      <div class="summary-card"><div class="k">Completed</div><div class="v">${summary.completed}</div></div>
      <div class="summary-card"><div class="k">Success</div><div class="v ok">${summary.success}</div></div>
      <div class="summary-card"><div class="k">Errors</div><div class="v ${summary.errors ? "bad" : ""}">${summary.errors}</div></div>
      <div class="summary-card"><div class="k">Total time</div><div class="v">${fmtMs(summary.totalMs || elapsed)}</div></div>
    </div>
  </section>`;
}

function renderGrid() {
  const entries = state.batch.entries;
  if (!entries.length) {
    return emptyState(
      "No subset selected",
      "Go to Setup, check the images you want and press Run selected. There is no whole-folder run action.",
      true,
    );
  }
  return `<div class="result-grid">${entries
    .map((entry) => {
      const manifest = entry.manifest;
      const final = manifest ? finalOutput(manifest) : null;
      const thumb = final?.url || datasetUrl("thumb", rootPath(), entry.rel, 320);
      const stages = manifest ? imageStages(manifest).length : 0;
      const time = manifest?.summary?.total_ms;
      return `<article class="result-card status-${esc(entry.status)}" data-result-rel="${esc(entry.rel)}" tabindex="0" role="button">
        <div class="result-card-thumb">
          <img src="${esc(thumb)}" alt="${esc(entry.name)}" loading="lazy">
          <span class="result-card-status">${statusBadge(entry.status)}</span>
          ${entry.status === "running" ? `<span class="result-running"><span class="spinner small"></span> running</span>` : ""}
        </div>
        <div class="result-card-body">
          <strong title="${esc(entry.rel)}">${esc(entry.name)}</strong>
          <span class="small muted">${esc(entry.class_name || "—")}</span>
          <div class="result-card-meta">
            <span class="chip"><span class="k">steps</span><span class="v">${stages || (entry.status === "ready" ? "—" : "0")}</span></span>
            <span class="chip"><span class="k">time</span><span class="v">${fmtMs(time)}</span></span>
          </div>
          ${entry.error ? `<div class="result-card-error">${esc(entry.error.message || "Run failed")}</div>` : ""}
          <span class="result-card-link">Open steps →</span>
        </div>
      </article>`;
    })
    .join("")}</div>`;
}

function bindGrid(host) {
  host.querySelectorAll("[data-result-rel]").forEach((card) => {
    const open = () => {
      state.batch.detailRel = card.dataset.resultRel;
      state.batch.compareStage = null;
      state.batch.compareMode = "slider";
      renderCurrent();
    };
    card.addEventListener("click", open);
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        open();
      }
    });
  });
}

function renderDetail(host) {
  const entry = state.batch.entries.find((item) => item.rel === state.batch.detailRel);
  if (!entry) {
    state.batch.detailRel = null;
    renderCurrent();
    return;
  }
  if (entry.status === "running") {
    host.innerHTML = `<div class="panel">${emptyState("Running this image", "Every pipeline step will appear here as soon as the run completes.", false)}</div>`;
    return;
  }
  if (entry.status === "ready") {
    host.innerHTML = `<div class="panel">${emptyState("Not run yet", "Press Run selected to execute the pipeline on this subset.", false)}</div>`;
    return;
  }
  if (entry.status === "error" || !entry.manifest) {
    const error = entry.error || {};
    host.innerHTML = `<div class="panel">
      <div class="error-block">
        <strong>${esc(error.message || "This image could not be processed.")}</strong>
        ${error.details ? `<div>${esc(error.details)}</div>` : ""}
        ${error.suggestion ? `<div class="suggestion"><strong>Suggestion:</strong> ${esc(error.suggestion)}</div>` : ""}
      </div>
      <p class="small muted" style="margin-top:10px">${esc(entry.rel)}</p>
    </div>`;
    return;
  }

  const manifest = entry.manifest;
  const compareStage = state.batch.compareStage;
  const compareMode = state.batch.compareMode || "slider";
  host.innerHTML = renderManifestDetail(manifest, {
    compareStageId: compareStage,
    compareMode,
    back: false,
  });
  host.querySelector("[data-result-back]")?.addEventListener("click", () => {
    state.batch.detailRel = null;
    renderCurrent();
  });
  bindComparison(host, manifest, ({ stageId, mode }) => {
    if (stageId !== undefined) state.batch.compareStage = stageId;
    if (mode !== undefined) state.batch.compareMode = mode;
    renderCurrent();
  });
  drawAllCharts(host);
  renderActions();
}

function renderCurrent() {
  if (state.activePage !== "run") return;
  const host = $("#page-run");
  if (!host) return;
  syncBatchPreview();
  if (state.batch.detailRel) {
    renderDetail(host);
    renderActions();
    return;
  }
  host.innerHTML = `${renderProgressPanel()}
    <div class="grid-head"><h2>Images in this batch</h2><span class="muted small">${state.batch.entries.length} selected · click a card for every pipeline step and the original comparison</span></div>
    ${renderGrid()}`;
  bindGrid(host);
  renderActions();
}

export function render(host) {
  syncBatchPreview();
  renderCurrent();
  maybeStartPending();
}

function maybeStartPending() {
  const pending = state.pendingRun;
  if (!pending || state.batch.running) return;
  state.pendingRun = null;
  const mode = pending.mode === "single" ? "single" : "selected";
  startBatch(mode, pending.rel);
}

export async function startBatch(mode = "selected", singleRel = null) {
  if (state.batch.running) {
    toast("A batch is already running.", "info");
    return;
  }
  const check = validatePipeline();
  if (!check.ok) {
    toast(check.message, "error", 7000);
    window.location.hash = "#/design";
    return;
  }
  let images;
  if (mode === "single") {
    const image = datasetImage(singleRel);
    if (!image) {
      toast("That image is no longer in the loaded folder.", "error");
      return;
    }
    images = [image];
  } else {
    images = selectedImages();
  }
  if (!images.length) {
    toast("Select at least one image in Setup first.", "error");
    return;
  }
  const batchId = `batch-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
  state.batch = {
    ...emptyBatch(),
    id: batchId,
    entries: images.map(makeEntry),
    running: true,
    startedAt: Date.now(),
    selectionKey: selectionKey(),
  };
  notify();
  renderCurrent();

  const total = images.length;
  try {
    for (let index = 0; index < state.batch.entries.length; index += 1) {
      if (state.batch.stopRequested) break;
      const entry = state.batch.entries[index];
      entry.status = "running";
      entry.started = Date.now();
      notify();
      renderCurrent();
      try {
        const data = await postJson("/api/run-dataset", {
          root: rootPath(),
          rel: entry.rel,
          pipeline: pipelinePayload(),
          batch: {
            id: batchId,
            index: index + 1,
            total,
            label: mode === "single" ? "single image" : "selected subset",
          },
        });
        entry.manifest = data.experiment;
        entry.status = "success";
        entry.duration = Date.now() - entry.started;
      } catch (error) {
        entry.status = "error";
        entry.error = {
          message: error.message || "Run failed.",
          details: error.details,
          suggestion: error.suggestion,
        };
        entry.duration = Date.now() - entry.started;
      }
      notify();
      renderCurrent();
    }
  } finally {
    state.batch.running = false;
    state.batch.finishedAt = Date.now();
    state.batch.stopRequested = false;
    const summary = computeSummary();
    notify();
    renderCurrent();
    if (summary.errors) {
      toast(
        `Batch finished: ${summary.success} succeeded, ${summary.errors} failed.`,
        "error",
        6000,
      );
    } else {
      toast(
        `Batch finished: ${summary.success} image${summary.success === 1 ? "" : "s"} processed.`,
        "success",
      );
    }
  }
}
