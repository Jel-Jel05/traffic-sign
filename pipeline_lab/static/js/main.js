/* Traffic Sign Processing Lab — main router and shell. */

import { api } from "./api.js";
import {
  state,
  loadSavedState,
  buildOpMap,
  applyCatalogToPipeline,
  saveState,
} from "./state.js";
import { render as renderSetup } from "./setup.js";
import { render as renderDesign } from "./design.js";
import { render as renderRun } from "./run.js";
import { render as renderHistory, loadExperiments } from "./history.js";
import { $, $$, esc, toast, bindGlobalOverlays } from "./ui.js";

const PAGES = {
  setup: { id: "page-setup", render: renderSetup },
  design: { id: "page-design", render: renderDesign },
  run: { id: "page-run", render: renderRun },
  history: { id: "page-history", render: renderHistory },
};

const TITLES = {
  setup: ["Setup", "Choose a dataset folder and the images to process."],
  design: ["Design", "Build the pipeline. Every block shows its inputs and outputs."],
  run: ["Run", "Execute the pipeline over the selected subset."],
  history: ["History", "Open previous experiments, compare stages, explore features."],
};

async function init() {
  bindGlobalOverlays();
  loadSavedState();

  // Sidebar badges react to state changes from any page module.
  document.addEventListener("lab:state", renderSidebarSummary);

  // Sidebar navigation
  $$(".nav-item").forEach((button) => {
    button.addEventListener("click", () => {
      window.location.hash = `#/${button.dataset.page}`;
    });
  });

  // Operation catalog (also seeds the design page and design validation)
  try {
    const catalog = await api("/api/catalog");
    buildOpMap(catalog);
    applyCatalogToPipeline();
    state.catalog = catalog;
    const badge = $("#serverBadge");
    if (badge) {
      badge.textContent = "local backend ready";
      badge.className = "badge badge-ok";
    }
  } catch (error) {
    const badge = $("#serverBadge");
    if (badge) {
      badge.textContent = "backend unavailable";
      badge.className = "badge badge-error";
    }
    toast(`Could not load the operation catalog: ${error.message}`, "error", 7000);
  }

  // Remembered dataset folder (server-side config)
  try {
    state.config = await api("/api/config");
  } catch (_) {
    /* A brand-new install has no config yet. */
  }

  // Initial page
  navigate(window.location.hash.slice(1) || "setup", true);
  window.addEventListener("hashchange", () => navigate(window.location.hash.slice(1)));
}

function navigate(raw, force = false) {
  const pageName = String(raw || "setup").replace(/^\/+/, "");
  const page = PAGES[pageName];
  if (!page) return;
  if (!force && state.activePage === pageName) return;

  $$(".page").forEach((p) => (p.hidden = true));
  const pageEl = $(`#${page.id}`);
  if (!pageEl) return;
  pageEl.hidden = false;

  $$(".nav-item").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.page === pageName);
  });

  state.activePage = pageName;
  saveState();

  const [title, subtitle] = TITLES[pageName] || [pageName, ""];
  $("#pageTitle").textContent = title;
  $("#pageSubtitle").textContent = subtitle;

  renderSidebarSummary();

  const actions = $("#pageActions");
  if (actions) actions.innerHTML = "";
  Promise.resolve(page.render(pageEl, actions)).catch((error) => {
    toast(error?.message || "This page could not be rendered.", "error", 6000);
  });
}

function renderSidebarSummary() {
  const dsHost = $("#sidebarDataset");
  if (dsHost) {
    const index = state.dataset.index;
    if (index) {
      dsHost.innerHTML = `<strong>${esc(index.name)}</strong>
        <span class="mono small">${esc(index.root)}</span>
        <span class="badge badge-ok">${index.total.toLocaleString()} images</span>
        <span class="small muted">${state.selected.size} selected</span>`;
    } else if (state.dataset.root) {
      const name = String(state.dataset.root).split(/[\\/]/).filter(Boolean).pop();
      dsHost.innerHTML = `<span class="muted small">Loading ${esc(name || "folder")}…</span>`;
    } else {
      dsHost.textContent = "No folder loaded";
    }
  }

  const plHost = $("#sidebarPipeline");
  if (plHost) {
    if (state.pipeline.length) {
      const enabled = state.pipeline.filter((stage) => stage.enabled).length;
      plHost.innerHTML = `<strong>${state.pipeline.length} stage${state.pipeline.length === 1 ? "" : "s"}</strong>
        <span class="badge badge-ok">${enabled} enabled</span>
        <span class="small muted">${state.pipeline
          .map((stage) => stage.short_name || stage.label || stage.operation)
          .join(" → ")}</span>`;
    } else {
      plHost.textContent = "No stages";
    }
  }

  const selectedCount = state.selected.size;
  const setupBadge = $("#navSetupBadge");
  if (setupBadge) {
    setupBadge.textContent = String(selectedCount);
    setupBadge.hidden = !selectedCount;
  }

  const designBadge = $("#navDesignBadge");
  if (designBadge) {
    const enabledCount = state.pipeline.filter((stage) => stage.enabled).length;
    designBadge.textContent = String(enabledCount);
    designBadge.hidden = !enabledCount;
  }

  const runBadge = $("#navRunBadge");
  if (runBadge) {
    if (state.batch.running) {
      const completed = (state.batch.entries || []).filter((entry) =>
        ["success", "error"].includes(entry.status),
      ).length;
      runBadge.textContent = String(completed);
      runBadge.hidden = false;
    } else {
      runBadge.textContent = String(selectedCount);
      runBadge.hidden = !selectedCount;
    }
  }
}

// While the history page is visible, refresh its list after a batch in Run.
document.addEventListener("lab:state", () => {
  if (state.activePage === "history" && state.batch.finishedAt && !state.batch.running) {
    loadExperiments();
  }
});

document.addEventListener("DOMContentLoaded", init);
