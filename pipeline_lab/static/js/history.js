/* History page: experiment list, open-to-detail, and A/B stage comparison. */

import { api } from "./api.js";
import {
  state,
  saveState,
  stageShortName,
} from "./state.js";
import {
  renderManifestDetail,
  bindComparison,
  stagePreview,
} from "./results.js";
import { drawAllCharts } from "./charts.js";
import {
  $,
  esc,
  fmtMs,
  fmtDate,
  toast,
  setBusy,
  emptyState,
} from "./ui.js";

let detailToken = 0;

export async function loadExperiments() {
  const list = $("#historyList");
  const count = $("#historyCount");
  if (list) list.innerHTML = `<div class="status-line is-loading"><span class="spinner small"></span> Loading experiments…</div>`;
  try {
    const data = await api("/api/experiments");
    state.history.experiments = data.experiments || [];
    saveState();
    renderHistoryList();
    renderCompare();
    if (state.history.current) renderDetail();
    return state.history.experiments;
  } catch (error) {
    if (list) {
      list.innerHTML = `<div class="status-line is-error"><strong>No experiment list</strong><span>${esc(error.message || "Backend unavailable.")}</span></div>`;
    }
    return [];
  }
}

function renderHistoryList() {
  const host = $("#historyList");
  if (!host) return;
  const experiments = state.history.experiments || [];
  const count = $("#historyCount");
  if (count) {
    count.textContent = experiments.length
      ? `${experiments.length} stored run${experiments.length === 1 ? "" : "s"}`
      : "no runs yet";
  }

  if (!experiments.length) {
    host.innerHTML = emptyState(
      "No experiments yet",
      "Run the pipeline on your selected images — every stored run lands here.",
      false,
    );
    return;
  }

  host.innerHTML = experiments
    .map((item) => {
      const current = state.history.current === item.id;
      const busy = current && $("#historyDetail").innerHTML.includes("spinner");
      return `<div class="history-item ${current ? "is-current" : ""}" data-exp-id="${esc(item.id)}">
        <div class="history-item-info">
          <span class="history-item-name mono" title="${esc(item.filename)}">${esc(item.filename)}</span>
          <span class="history-item-time">${esc(fmtDate(item.created_at))}</span>
        </div>
        <div class="history-item-badges">
          <span class="badge badge-neutral">${item.stages} stage${item.stages === 1 ? "" : "s"}</span>
          <span class="badge badge-ok">${item.success} ok</span>
          ${item.errors ? `<span class="badge badge-error">${item.errors} err</span>` : ""}
          ${item.disabled ? `<span class="badge badge-neutral">${item.disabled} off</span>` : ""}
          <span class="badge badge-neutral">${fmtMs(item.total_ms)}</span>
        </div>
        <div class="history-item-actions">
          <button class="btn btn-secondary btn-small" type="button" data-open-exp="${esc(item.id)}" ${busy ? "disabled" : ""}>Open</button>
          <button class="icon-btn icon-btn-danger" type="button" data-delete-exp="${esc(item.id)}" title="Delete this experiment" aria-label="Delete experiment">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 6h12M8 6V4h4v2m-6 0 1 10h6l1-10" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </button>
        </div>
      </div>`;
    })
    .join("");

  bindHistoryList();
}

function bindHistoryList() {
  const host = $("#historyList");
  if (!host) return;
  host.querySelectorAll("[data-open-exp]").forEach((button) => {
    button.addEventListener("click", () => openExperiment(button.dataset.openExp));
  });
  host.querySelectorAll("[data-delete-exp]").forEach((button) => {
    button.addEventListener("click", () => deleteExperiment(button.dataset.deleteExp));
  });
}

async function openExperiment(id) {
  if (!id || state.history.loading) return;
  state.history.loading = true;
  setBusy(true, "Loading stored experiment…");
  const token = ++detailToken;
  try {
    const data = await api(`/api/experiments/${encodeURIComponent(id)}`);
    if (token !== detailToken) return;
    state.history.current = id;
    state.history.currentManifest = data.experiment;
    saveState();
    renderDetail();
    renderHistoryList();
    renderCompare();
    toast(`Experiment “${data.experiment.filename}” open below.`, "success");
  } catch (error) {
    if (token !== detailToken) return;
    toast(error.message || "Could not open the experiment.", "error", 6000);
  } finally {
    if (token === detailToken) {
      state.history.loading = false;
      setBusy(false);
    }
  }
}

async function deleteExperiment(id) {
  if (!id) return;
  if (!window.confirm("Delete this experiment and all of its stored outputs?")) return;
  setBusy(true, "Deleting experiment…");
  try {
    await api(`/api/experiments/${encodeURIComponent(id)}`, { method: "DELETE" });
    state.history.experiments = (state.history.experiments || []).filter((item) => item.id !== id);
    if (state.history.compare.aExp === id) state.history.compare.aExp = null;
    if (state.history.compare.bExp === id) state.history.compare.bExp = null;
    if (state.history.current === id) {
      state.history.current = null;
      const detail = $("#historyDetail");
      if (detail) {
        detail.innerHTML = emptyState("No experiment open", "Pick a stored run from the list.", true);
      }
    }
    saveState();
    renderHistoryList();
    renderCompare();
    toast("Experiment deleted.", "info");
  } catch (error) {
    toast(error.message || "Delete failed.", "error", 6000);
  } finally {
    setBusy(false);
  }
}

function asyncRenderDetail(manifest) {
  const detailHost = $("#historyDetail");
  if (!detailHost) return;
  detailHost.innerHTML = renderManifestDetail(manifest, {
    back: false,
    compareStageId: null,
    compareMode: "slider",
  });
  bindComparison(detailHost, manifest, ({ stageId, mode }) => {
    if (stageId !== undefined) state.history.compare.aStage = stageId;
    if (mode !== undefined) state.history.compare.compareMode = mode;
    renderCompare();
  });
  drawAllCharts(detailHost);
}

function renderDetail() {
  const detailHost = $("#historyDetail");
  const manifest = state.history.currentManifest;
  if (!detailHost) return;
  if (!manifest) {
    if (state.history.current) {
      detailHost.innerHTML = `<div class="panel"><div class="status-line is-loading"><span class="spinner small"></span> Loading experiment ${esc(state.history.current)}…</div></div>`;
      detailToken += 1;
      api(`/api/experiments/${encodeURIComponent(state.history.current)}`)
        .then((data) => {
          if (state.history.currentManifest !== data.experiment) {
            state.history.currentManifest = data.experiment;
            asyncRenderDetail(data.experiment);
            renderCompare();
          }
        })
        .catch((error) => {
          if (state.history.current) {
            detailHost.innerHTML = `<div class="panel"><div class="status-line is-error"><strong>Could not load the experiment</strong><span>${esc(error.message || "")}</span></div></div>`;
          }
        });
    } else {
      detailHost.innerHTML = emptyState("No experiment open", "Pick a stored run from the list, or run a new batch on the Run page.", true);
    }
    return;
  }
  asyncRenderDetail(manifest);
}

/* ------------------------------------------------------------------ */
/* A/B comparison between two stored experiments                      */
/* ------------------------------------------------------------------ */

function compareableStages(manifest) {
  return (manifest?.stages || []).filter(
    (stage) => stage.status === "success" && !!stagePreview(stage),
  );
}

function compareLabel(stage) {
  return `${stage.order}. ${stageShortName(stage)}`;
}

function renderCompare() {
  const host = $("#compareHost");
  if (!host) return;
  const experiments = state.history.experiments || [];
  if (!experiments.length) {
    host.innerHTML = `<div class="panel">${emptyState("Nothing to compare", "Stored experiments appear here as soon as you run the pipeline.", false)}</div>`;
    return;
  }

  const compare = state.history.compare;
  if (!compare.aExp) compare.aExp = state.history.current || experiments[0].id;
  if (!compare.bExp) {
    compare.bExp =
      experiments.find((item) => item.id !== compare.aExp)?.id || compare.aExp;
  }
  // Drop selections that no longer exist (deleted experiments).
  const known = new Set(experiments.map((item) => item.id));
  if (!known.has(compare.aExp)) compare.aExp = experiments[0].id;
  if (!known.has(compare.bExp)) compare.bExp = compare.aExp;

  host.innerHTML = `<div class="panel">
    <div class="panel-head">
      <div>
        <h2>Compare experiments</h2>
        <p class="panel-lede">Line up the same pipeline output from two stored runs and weigh them side by side.</p>
      </div>
    </div>
    <div class="compare-controls">
      <div class="compare-control">
        <span class="control-title">Experiment A</span>
        <select class="text-input" data-compare-exp-a>
          ${experiments
            .map((item) => `<option value="${esc(item.id)}" ${item.id === compare.aExp ? "selected" : ""}>${esc(item.filename)} · ${esc(fmtDate(item.created_at))}</option>`)
            .join("")}
        </select>
        <select class="text-input" data-compare-stage-a><option value="">Loading…</option></select>
      </div>
      <div class="compare-control">
        <span class="control-title">Experiment B</span>
        <select class="text-input" data-compare-exp-b>
          ${experiments
            .map((item) => `<option value="${esc(item.id)}" ${item.id === compare.bExp ? "selected" : ""}>${esc(item.filename)} · ${esc(fmtDate(item.created_at))}</option>`)
            .join("")}
        </select>
        <select class="text-input" data-compare-stage-b><option value="">Loading…</option></select>
      </div>
    </div>
    <div data-compare-panels><div class="status-line is-loading"><span class="spinner small"></span> Loading outputs…</div></div>
  </div>`;

  let manifests = {};
  const getManifest = (id) => manifests[id] || (manifests[id] = api(`/api/experiments/${encodeURIComponent(id)}`).then((data) => data.experiment));

  const fillStageOptions = (hostEl, stages, selectedId) => {
    hostEl.innerHTML = stages.length
      ? stages
          .map((stage) => `<option value="${esc(stage.stage_id)}" ${stage.stage_id === selectedId ? "selected" : ""}>${esc(compareLabel(stage))}</option>`)
          .join("")
      : `<option value="">No successful image stage</option>`;
  };

  const loadSide = (side) => {
    const expId = side === "a" ? compare.aExp : compare.bExp;
    return getManifest(expId).then(
      (manifest) => {
        const stages = compareableStages(manifest);
        const stageSel = $(`[data-compare-stage-${side}]`, host);
        if (stageSel) fillStageOptions(stageSel, stages, compare[`${side}Stage`]);
        return stages;
      },
      () => [],
    );
  };

  const renderPanels = () => {
    Promise.all([loadSide("a"), loadSide("b")]).then(([stagesA, stagesB]) => {
      const panelHost = $("[data-compare-panels]", host);
      if (!panelHost) return;
      const panel = (title, subtitle, url, caption) => {
        const imageHtml = url
          ? `<button class="compare-panel-img" type="button" data-open-image="${esc(url)}" data-image-label="${esc(title)}"><img src="${esc(url)}" alt="${esc(title)}" loading="lazy"></button>`
          : `<div class="compare-empty">No image for this stage</div>`;
        return `<div class="compare-panel">
          <div class="compare-panel-head"><strong>${esc(title)}</strong><span>${esc(subtitle || "")}</span></div>
          ${imageHtml}
          ${caption ? `<div class="compare-caption">${esc(caption)}</div>` : ""}
        </div>`;
      };

      const manifestOf = (id) => manifests[id];
      const stageA = stagesA.find((stage) => stage.stage_id === compare.aStage) || null;
      const stageB = stagesB.find((stage) => stage.stage_id === compare.bStage) || null;
      const originalA = manifests[compare.aExp]?.original?.url || "";
      const meta = (manifest) => `${manifest?.original?.width || "?"}×${manifest?.original?.height || "?"}`;

      panelHost.innerHTML = `<div class="compare-grid">
        ${panel("Original (A)", meta(manifests[compare.aExp]), originalA, "Untouched dataset image from experiment A")}
        ${stageA ? panel(`A · ${stageShortName(stageA)}`, `stage ${stageA.order}`, stagePreview(stageA), `${fmtMs(stageA.duration_ms)} · ${esc(stageA.status)}`) : panel("A · no stage", "", null, "")}
        ${stageB ? panel(`B · ${stageShortName(stageB)}`, `stage ${stageB.order}`, stagePreview(stageB), `${fmtMs(stageB.duration_ms)} · ${esc(stageB.status)}`) : panel("B · no stage", "", null, "")}
      </div>`;
    });
  };

  const expSelect = (side) => $(`[data-compare-exp-${side}]`, host);
  const stageSelect = (side) => $(`[data-compare-stage-${side}]`, host);
  expSelect("a")?.addEventListener("change", (event) => {
    compare.aExp = event.target.value;
    compare.aStage = null;
    renderCompare();
  });
  expSelect("b")?.addEventListener("change", (event) => {
    compare.bExp = event.target.value;
    compare.bStage = null;
    renderCompare();
  });
  stageSelect("a")?.addEventListener("change", (event) => {
    compare.aStage = event.target.value || null;
    renderPanels();
  });
  stageSelect("b")?.addEventListener("change", (event) => {
    compare.bStage = event.target.value || null;
    renderPanels();
  });

  renderPanels();
}

export function render(host) {
  host.innerHTML = `
    <div class="history-layout">
      <section class="panel history-panel">
        <div class="panel-head">
          <div>
            <h2>Stored experiments</h2>
            <p class="panel-lede">Every run is kept per experiment and never overwritten.</p>
          </div>
          <span class="small muted" id="historyCount"></span>
        </div>
        <div class="history-list" id="historyList"></div>
      </section>
      <section class="history-detail">
        <div id="historyDetail"></div>
        <div id="compareHost" class="history-compare"></div>
      </section>
    </div>`;

  loadExperiments().then(() => {
    renderDetail();
    renderCompare();
  });
}
