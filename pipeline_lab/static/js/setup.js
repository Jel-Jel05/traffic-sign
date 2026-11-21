/* Setup page: dataset folder, image browser and selection. */

import { api, putJson } from "./api.js";
import {
  state,
  loadDataset,
  loadImageMeta,
  selectedImages,
  notify,
  saveState,
} from "./state.js";
import {
  $,
  esc,
  fmtBytes,
  datasetUrl,
  toast,
  setBusy,
  emptyState,
} from "./ui.js";

let hostRef = null;
let actionsRef = null;
let previewToken = 0;
let loadingIndex = false;

function rootPath() {
  return state.dataset.index?.root || state.dataset.root || "";
}

function classFilterValue(image) {
  return image.class_id === null || image.class_id === undefined
    ? "unlabelled"
    : String(image.class_id);
}

function filteredImages() {
  const index = state.dataset.index;
  if (!index) return [];
  const query = state.setup.search.trim().toLowerCase();
  const classFilter = state.setup.classFilter;
  let images = index.images;
  if (query) {
    images = images.filter(
      (image) =>
        image.rel.toLowerCase().includes(query) ||
        image.name.toLowerCase().includes(query) ||
        image.class_name.toLowerCase().includes(query),
    );
  }
  if (classFilter !== "all") {
    images = images.filter((image) => classFilterValue(image) === classFilter);
  }
  if (state.setup.sort === "class") {
    images = [...images].sort(
      (a, b) =>
        (a.class_id ?? 999) - (b.class_id ?? 999) ||
        a.name.localeCompare(b.name),
    );
  }
  return images;
}

function updateActions() {
  if (!actionsRef) return;
  const count = state.selected.size;
  const root = state.dataset.root || "";
  actionsRef.innerHTML = `
    <button class="btn btn-ghost btn-small" type="button" id="setupRefresh" ${root ? "" : "disabled"}>Refresh folder</button>
    <button class="btn btn-secondary" type="button" id="setupDesign">Design pipeline</button>
    <button class="btn btn-primary" type="button" id="setupRun" ${count ? "" : "disabled"}>
      Run selected${count ? ` (${count})` : ""}
    </button>`;
  $("#setupRefresh")?.addEventListener("click", () => reloadDataset());
  $("#setupDesign")?.addEventListener("click", () => {
    window.location.hash = "#/design";
  });
  $("#setupRun")?.addEventListener("click", () => {
    if (!state.selected.size) {
      toast("Select at least one image first.", "error");
      return;
    }
    state.pendingRun = { mode: "selected" };
    window.location.hash = "#/run";
  });
}

function renderStatus() {
  const host = $("#datasetStatus");
  if (!host) return;
  if (state.dataset.loading || loadingIndex) {
    host.innerHTML = `<div class="status-line is-loading"><span class="spinner small"></span> Scanning ${esc(state.dataset.root || "folder")}…</div>`;
    return;
  }
  if (state.dataset.error) {
    host.innerHTML = `<div class="status-line is-error"><strong>Could not load this folder</strong><span>${esc(state.dataset.error.message || state.dataset.error)}</span>${state.dataset.error.suggestion ? `<span>${esc(state.dataset.error.suggestion)}</span>` : ""}</div>`;
    return;
  }
  if (!state.dataset.index) {
    host.innerHTML = `<div class="status-line"><span>No dataset loaded yet. Enter a folder path or browse the local filesystem.</span></div>`;
    return;
  }
  const index = state.dataset.index;
  const classes = index.classes || [];
  host.innerHTML = `<div class="dataset-loaded">
    <div class="dataset-loaded-head">
      <div>
        <strong>${esc(index.name)}</strong>
        <span class="mono small">${esc(index.root)}</span>
      </div>
      <span class="badge badge-ok">${index.total.toLocaleString()} images</span>
    </div>
    <div class="class-chips">
      ${classes
        .map(
          (item) =>
            `<button class="class-chip" type="button" data-filter-class="${item.id === null ? "unlabelled" : item.id}">
              <span>${esc(item.name)}</span><strong>${item.count.toLocaleString()}</strong>
            </button>`,
        )
        .join("")}
    </div>
    ${index.truncated ? `<div class="result-note">The folder is larger than the index limit (${index.limits?.max_files?.toLocaleString?.() || index.limits?.max_files} files). Only the first files are shown.</div>` : ""}
    ${index.skipped ? `<div class="small muted">${index.skipped} unreadable or empty files were skipped.</div>` : ""}
  </div>`;
  host.querySelectorAll("[data-filter-class]").forEach((button) => {
    button.addEventListener("click", () => {
      state.setup.classFilter = button.dataset.filterClass;
      state.setup.page = 0;
      renderGrid();
      bindToolbar();
      saveState();
    });
  });
}

function renderRecent() {
  const host = $("#recentRoots");
  if (!host) return;
  const config = state.config || {};
  const recent = [config.suggested_root, ...(config.recent_roots || [])]
    .filter(Boolean)
    .filter((value, index, all) => all.indexOf(value) === index)
    .slice(0, 6);
  if (!recent.length) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = `<span class="recent-label">Recent</span>${recent
    .map(
      (path) =>
        `<button class="recent-chip" type="button" data-recent="${esc(path)}" title="${esc(path)}">${esc(path.split(/[\\/]/).filter(Boolean).pop() || path)}</button>`,
    )
    .join("")}`;
  host.querySelectorAll("[data-recent]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = $("#datasetPath");
      if (input) input.value = button.dataset.recent;
      loadFolder(button.dataset.recent);
    });
  });
}

function renderSelectionBar() {
  const host = $("#selectionBar");
  if (!host) return;
  const count = state.selected.size;
  const total = state.dataset.index?.total || 0;
  host.innerHTML = `
    <div class="selection-left">
      <span class="selection-count">${count}</span>
      <div>
        <strong>${count === 1 ? "image selected" : "images selected"}</strong>
        <span class="small muted">${total ? `of ${total.toLocaleString()} in this folder` : "load a folder to begin"}</span>
      </div>
    </div>
    <div class="selection-actions">
      <button class="btn btn-secondary btn-small" type="button" id="selectPage" ${state.dataset.index ? "" : "disabled"}>Select page</button>
      <button class="btn btn-ghost btn-small" type="button" id="clearSelection" ${count ? "" : "disabled"}>Clear</button>
    </div>`;
  $("#selectPage")?.addEventListener("click", () => {
    const images = pageImages();
    images.forEach((image) => state.selected.add(image.rel));
    afterSelectionChange();
    toast(`Selected ${images.length} visible image${images.length === 1 ? "" : "s"}.`, "success");
  });
  $("#clearSelection")?.addEventListener("click", () => {
    state.selected.clear();
    afterSelectionChange();
  });
}

function pageImages() {
  const images = filteredImages();
  const size = state.setup.pageSize;
  const pages = Math.max(1, Math.ceil(images.length / size));
  const page = Math.min(state.setup.page, pages - 1);
  state.setup.page = page;
  return images.slice(page * size, page * size + size);
}

function renderGrid() {
  const host = $("#imageGrid");
  if (!host) return;
  if (!state.dataset.index) {
    host.innerHTML = emptyState(
      "No images to browse yet",
      "Choose a dataset folder above, then pick the images you want to process.",
      true,
    );
    $("#gridMeta").textContent = "";
    $("#gridPager").innerHTML = "";
    return;
  }
  const all = filteredImages();
  const images = pageImages();
  const totalPages = Math.max(1, Math.ceil(all.length / state.setup.pageSize));
  $("#gridMeta").textContent = `${all.length.toLocaleString()} match${all.length === 1 ? "" : "es"} · page ${state.setup.page + 1} of ${totalPages.toLocaleString()}`;

  if (!all.length) {
    host.innerHTML = emptyState(
      "No images match the current filters",
      "Try a different search term or class filter.",
      true,
    );
  } else {
    host.innerHTML = images
      .map((image) => {
        const selected = state.selected.has(image.rel);
        const thumb = datasetUrl("thumb", rootPath(), image.rel, 220);
        return `<div class="image-card${selected ? " is-selected" : ""}" data-rel="${esc(image.rel)}" tabindex="0" role="checkbox" aria-checked="${selected}">
          <label class="image-check" title="${selected ? "Deselect" : "Select"}">
            <input type="checkbox" ${selected ? "checked" : ""} tabindex="-1" aria-hidden="true">
            <span></span>
          </label>
          <div class="image-thumb">
            <img src="${thumb}" alt="${esc(image.name)}" loading="lazy">
          </div>
          <div class="image-card-body">
            <span class="image-name" title="${esc(image.rel)}">${esc(image.name)}</span>
            <span class="image-class">${esc(image.class_name)}</span>
          </div>
          <div class="image-card-actions">
            <button type="button" data-preview-rel="${esc(image.rel)}" title="Preview image">Preview</button>
          </div>
        </div>`;
      })
      .join("");
  }

  const pager = $("#gridPager");
  pager.innerHTML = `
    <button class="mini-btn" type="button" data-page-prev ${state.setup.page <= 0 ? "disabled" : ""}>← Prev</button>
    <span class="small muted">${state.setup.page + 1} / ${totalPages}</span>
    <button class="mini-btn" type="button" data-page-next ${state.setup.page >= totalPages - 1 ? "disabled" : ""}>Next →</button>`;
  pager.querySelector("[data-page-prev]")?.addEventListener("click", () => {
    state.setup.page = Math.max(0, state.setup.page - 1);
    renderGrid();
    renderPreview();
  });
  pager.querySelector("[data-page-next]")?.addEventListener("click", () => {
    state.setup.page = Math.min(totalPages - 1, state.setup.page + 1);
    renderGrid();
    renderPreview();
  });

  host.querySelectorAll("[data-rel]").forEach((card) => {
    const rel = card.dataset.rel;
    const toggle = () => {
      if (state.selected.has(rel)) state.selected.delete(rel);
      else state.selected.add(rel);
      afterSelectionChange();
    };
    card.addEventListener("click", (event) => {
      if (event.target.closest("[data-preview-rel]")) return;
      toggle();
    });
    card.addEventListener("keydown", (event) => {
      if (event.key === " " || event.key === "Enter") {
        event.preventDefault();
        toggle();
      }
    });
  });
  host.querySelectorAll("[data-preview-rel]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      state.setup.previewRel = button.dataset.previewRel;
      renderPreview();
    });
  });
}

function afterSelectionChange() {
  saveState();
  renderGrid();
  renderSelectionBar();
  updateActions();
  renderPreview();
  document.dispatchEvent(new CustomEvent("lab:state"));
}

async function renderPreview() {
  const host = $("#previewPane");
  if (!host) return;
  const images = filteredImages();
  const rel =
    state.setup.previewRel ||
    (state.selected.size ? Array.from(state.selected)[0] : null) ||
    images[state.setup.page * state.setup.pageSize]?.rel ||
    state.dataset.index?.images[0]?.rel;
  state.setup.previewRel = rel || null;
  if (!rel || !state.dataset.index) {
    host.innerHTML = emptyState("No preview", "Select an image to inspect it here.", false);
    return;
  }
  const image = state.dataset.index.images.find((item) => item.rel === rel);
  if (!image) {
    host.innerHTML = emptyState("No preview", "Select an image to inspect it here.", false);
    return;
  }
  const token = ++previewToken;
  const selected = state.selected.has(rel);
  host.innerHTML = `<div class="preview-head">
      <div>
        <strong title="${esc(image.rel)}">${esc(image.name)}</strong>
        <span class="small muted">${esc(image.rel)}</span>
      </div>
      <span class="badge badge-neutral">${esc(image.class_name)}</span>
    </div>
    <button class="preview-image" type="button" data-open-image="${esc(datasetUrl("file", rootPath(), image.rel))}" data-image-label="${esc(image.rel)}">
      <img src="${esc(datasetUrl("file", rootPath(), image.rel))}" alt="${esc(image.name)}">
    </button>
    <div class="preview-meta-grid" id="previewMeta">
      <div><span class="meta-label">Class</span><span class="meta-value">${esc(image.class_name)}</span></div>
      <div><span class="meta-label">File size</span><span class="meta-value">${esc(fmtBytes(image.size))}</span></div>
      <div><span class="meta-label">Dimensions</span><span class="meta-value">…</span></div>
      <div><span class="meta-label">Status</span><span class="meta-value">${selected ? "selected" : "not selected"}</span></div>
    </div>
    <div class="preview-actions">
      <button class="btn btn-secondary btn-small" type="button" id="previewToggle">${selected ? "Deselect" : "Select"} image</button>
      <button class="btn btn-primary btn-small" type="button" id="previewRun">Run this image</button>
    </div>`;
  $("#previewToggle")?.addEventListener("click", () => {
    if (state.selected.has(rel)) state.selected.delete(rel);
    else state.selected.add(rel);
    afterSelectionChange();
  });
  $("#previewRun")?.addEventListener("click", () => {
    state.pendingRun = { mode: "single", rel };
    window.location.hash = "#/run";
  });
  const meta = await loadImageMeta(rel);
  if (token !== previewToken) return;
  const hostMeta = $("#previewMeta");
  if (hostMeta && meta) {
    hostMeta.innerHTML = `
      <div><span class="meta-label">Class</span><span class="meta-value">${esc(meta.class_name)}</span></div>
      <div><span class="meta-label">File size</span><span class="meta-value">${esc(fmtBytes(meta.size))}</span></div>
      <div><span class="meta-label">Dimensions</span><span class="meta-value">${meta.width}×${meta.height}</span></div>
      <div><span class="meta-label">Status</span><span class="meta-value">${state.selected.has(rel) ? "selected" : "not selected"}</span></div>`;
  }
}

function bindToolbar() {
  const search = $("#imageSearch");
  if (search) search.value = state.setup.search;
  const classFilter = $("#classFilter");
  if (classFilter) {
    const index = state.dataset.index;
    const options = [`<option value="all">All classes</option>`];
    (index?.classes || []).forEach((item) => {
      const value = item.id === null ? "unlabelled" : String(item.id);
      options.push(
        `<option value="${esc(value)}">${esc(item.name)} (${item.count})</option>`,
      );
    });
    classFilter.innerHTML = options.join("");
    classFilter.value = state.setup.classFilter;
  }
  const sort = $("#imageSort");
  if (sort) sort.value = state.setup.sort;
}

function bindStatic() {
  $("#loadFolder")?.addEventListener("click", () => {
    loadFolder($("#datasetPath")?.value || "");
  });
  $("#datasetPath")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") loadFolder(event.target.value);
  });
  $("#browseFolder")?.addEventListener("click", () => {
    openFolderBrowser($("#datasetPath")?.value || rootPath(), (picked) => {
      const input = $("#datasetPath");
      if (input) input.value = picked;
      loadFolder(picked);
    });
  });
  $("#imageSearch")?.addEventListener("input", (event) => {
    state.setup.search = event.target.value;
    state.setup.page = 0;
    saveState();
    renderGrid();
    renderPreview();
  });
  $("#classFilter")?.addEventListener("change", (event) => {
    state.setup.classFilter = event.target.value;
    state.setup.page = 0;
    saveState();
    renderGrid();
    renderPreview();
  });
  $("#imageSort")?.addEventListener("change", (event) => {
    state.setup.sort = event.target.value;
    state.setup.page = 0;
    saveState();
    renderGrid();
    renderPreview();
  });
}

async function loadFolder(path) {
  const value = String(path || "").trim();
  if (!value) {
    toast("Enter a dataset folder path first.", "error");
    return;
  }
  if (state.dataset.root !== value) {
    state.selected.clear();
    state.setup.previewRel = null;
  }
  state.dataset.root = value;
  state.dataset.index = null;
  state.dataset.loadedRoot = null;
  state.dataset.error = null;
  saveState();
  renderStatus();
  loadingIndex = true;
  renderStatus();
  try {
    await loadDataset({ force: true });
    loadingIndex = false;
    try {
      const config = await putJson("/api/config", { root: state.dataset.root });
      state.config = config;
    } catch (_) {
      /* Remembering the folder is optional. */
    }
    const input = $("#datasetPath");
    if (input) input.value = state.dataset.root;
    renderStatus();
    renderRecent();
    bindToolbar();
    renderGrid();
    renderSelectionBar();
    renderPreview();
    updateActions();
    document.dispatchEvent(new CustomEvent("lab:state"));
    toast(`Loaded ${state.dataset.index.total.toLocaleString()} images.`, "success");
  } catch (error) {
    loadingIndex = false;
    renderStatus();
    updateActions();
    toast(error.message || "Could not load the folder.", "error", 6000);
  }
}

async function reloadDataset() {
  if (!state.dataset.root) return;
  renderStatus();
  loadingIndex = true;
  renderStatus();
  try {
    await loadDataset({ force: true });
    loadingIndex = false;
    renderStatus();
    bindToolbar();
    renderGrid();
    renderSelectionBar();
    renderPreview();
    updateActions();
    toast("Folder index refreshed.", "success");
  } catch (error) {
    loadingIndex = false;
    renderStatus();
    toast(error.message || "Could not refresh the folder.", "error");
  }
}

function refreshAll() {
  renderStatus();
  renderRecent();
  bindToolbar();
  renderGrid();
  renderSelectionBar();
  renderPreview();
  updateActions();
}

export function render(host, actions) {
  hostRef = host;
  actionsRef = actions;
  host.innerHTML = `
    <div class="setup-layout">
      <section class="panel dataset-card">
        <div class="panel-head">
          <div>
            <h2>Dataset folder</h2>
            <p class="panel-lede">The local backend reads images in place. Nothing is copied and source files are never modified.</p>
          </div>
        </div>
        <div class="path-row">
          <input id="datasetPath" class="text-input mono" type="text" spellcheck="false" placeholder="/path/to/dataset" value="${esc(state.dataset.root || "")}">
          <button class="btn btn-secondary" type="button" id="browseFolder">Browse…</button>
          <button class="btn btn-primary" type="button" id="loadFolder">Load folder</button>
        </div>
        <div class="recent-row" id="recentRoots"></div>
        <div id="datasetStatus"></div>
      </section>

      <section class="panel selection-card">
        <div id="selectionBar"></div>
        <div class="selection-hint">
          <strong>Only checked images are ever run.</strong>
          <span class="small muted">There is no whole-folder run action. Use <em>Run selected</em> after picking the subset you need.</span>
        </div>
      </section>
    </div>

    <div class="browser-layout">
      <section class="panel browser-panel">
        <div class="browser-toolbar">
          <div class="browser-toolbar-left">
            <input id="imageSearch" class="text-input" type="search" placeholder="Search filename, path or class…" spellcheck="false">
            <select id="classFilter" aria-label="Filter by class"></select>
            <select id="imageSort" aria-label="Sort images">
              <option value="name">Sort: filename</option>
              <option value="class">Sort: class</option>
            </select>
          </div>
          <div class="small muted" id="gridMeta"></div>
        </div>
        <div class="image-grid" id="imageGrid"></div>
        <div class="grid-pager" id="gridPager"></div>
      </section>

      <aside class="panel preview-panel">
        <div id="previewPane"></div>
      </aside>
    </div>`;

  bindStatic();
  refreshAll();

  const hasRoot = !!state.dataset.root;
  if (hasRoot && !state.dataset.index && !state.dataset.loading && !loadingIndex) {
    loadingIndex = true;
    renderStatus();
    loadDataset({ force: true })
      .then(async () => {
        loadingIndex = false;
        try {
          state.config = await putJson("/api/config", { root: state.dataset.root });
        } catch (_) {
          /* ignore */
        }
        refreshAll();
      })
      .catch((error) => {
        loadingIndex = false;
        renderStatus();
        updateActions();
        toast(error.message || "Could not load the saved folder.", "error", 6000);
      });
  }
}

/* -------------------------------------------------------------------------
 * Local folder browser
 * ---------------------------------------------------------------------- */
async function openFolderBrowser(startPath, onPick) {
  let current = startPath || "";
  const modal = document.createElement("div");
  modal.className = "modal folder-modal";
  modal.innerHTML = `
    <div class="modal-backdrop" data-folder-close></div>
    <div class="folder-card" role="dialog" aria-modal="true" aria-label="Browse folders">
      <div class="folder-head">
        <strong>Choose a dataset folder</strong>
        <button class="icon-btn" type="button" data-folder-close aria-label="Close">
          <svg viewBox="0 0 20 20"><path d="m5 5 10 10M15 5 5 15" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>
        </button>
      </div>
      <div class="folder-path-row">
        <input class="text-input mono" id="folderPath" type="text" spellcheck="false" value="${esc(current)}">
        <button class="btn btn-secondary btn-small" type="button" id="folderGo">Go</button>
      </div>
      <div class="folder-current" id="folderCurrent">Loading…</div>
      <div class="folder-list" id="folderList"></div>
      <div class="folder-foot">
        <span class="small muted">Only directories are listed. Image files are read from the selected folder.</span>
        <button class="btn btn-primary" type="button" id="folderUse">Use this folder</button>
      </div>
    </div>`;
  document.body.appendChild(modal);
  document.body.style.overflow = "hidden";

  const close = () => {
    modal.remove();
    document.body.style.overflow = "";
  };
  const load = async (path) => {
    const listHost = $("#folderList", modal);
    listHost.innerHTML = `<div class="status-line is-loading"><span class="spinner small"></span> Reading folder…</div>`;
    try {
      const data = await api(`/api/fs/dirs?path=${encodeURIComponent(path || "")}`);
      current = data.path;
      $("#folderPath", modal).value = data.path;
      $("#folderCurrent", modal).innerHTML = `
        <div><strong>${esc(data.name)}</strong><span class="mono small">${esc(data.path)}</span></div>
        <span class="badge ${data.direct_images ? "badge-ok" : "badge-neutral"}">${data.direct_images} image${data.direct_images === 1 ? "" : "s"} here</span>`;
      const rows = [];
      if (data.parent) {
        rows.push(
          `<button class="folder-row" type="button" data-folder-path="${esc(data.parent)}"><span class="folder-icon">↑</span><span><strong>..</strong><span class="small muted">${esc(data.parent)}</span></span></button>`,
        );
      }
      (data.dirs || []).forEach((dir) => {
        rows.push(
          `<button class="folder-row" type="button" data-folder-path="${esc(dir.path)}">
            <span class="folder-icon">▸</span>
            <span><strong>${esc(dir.name)}</strong><span class="small muted">${dir.images} image${dir.images === 1 ? "" : "s"} directly · ${dir.dirs} folder${dir.dirs === 1 ? "" : "s"}</span></span>
          </button>`,
        );
      });
      listHost.innerHTML =
        rows.join("") || `<div class="status-line"><span>No subfolders. You can use this folder.</span></div>`;
      listHost.querySelectorAll("[data-folder-path]").forEach((button) => {
        button.addEventListener("click", () => load(button.dataset.folderPath));
      });
    } catch (error) {
      listHost.innerHTML = `<div class="status-line is-error"><strong>Cannot open folder</strong><span>${esc(error.message)}</span></div>`;
    }
  };

  modal.querySelectorAll("[data-folder-close]").forEach((button) =>
    button.addEventListener("click", close),
  );
  $("#folderGo", modal).addEventListener("click", () =>
    load($("#folderPath", modal).value),
  );
  $("#folderPath", modal).addEventListener("keydown", (event) => {
    if (event.key === "Enter") load(event.target.value);
  });
  $("#folderUse", modal).addEventListener("click", () => {
    const value = current || $("#folderPath", modal).value;
    close();
    if (value) onPick(value);
  });
  await load(current);
}
