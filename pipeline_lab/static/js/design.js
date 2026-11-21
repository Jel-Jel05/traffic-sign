/* Design page: catalog, pipeline builder, live flow ribbon and IO inspector. */

import {
  state,
  getOp,
  makeStage,
  outputPorts,
  resolveForUi,
  recommendedPipeline,
  applyCatalogToPipeline,
  pipelinePayload,
  validatePipeline,
  stageShortName,
  notify,
  saveState,
} from "./state.js";
import {
  $,
  $$,
  esc,
  clone,
  toast,
  downloadText,
  categoryClass,
  categoryLabel,
  portLabel,
  emptyState,
} from "./ui.js";

let hostRef = null;
let actionsRef = null;

const PORT_CLASS = {
  image: "port-image",
  segresult: "port-segresult",
  colormaps: "port-colormaps",
  mask: "port-mask",
  points: "port-points",
  model: "port-model",
  maps: "port-maps",
  features: "port-features",
};

function portBadge(port, label, note = "") {
  return `<span class="port-pill ${PORT_CLASS[port] || "port-generic"}" title="${esc(note)}">
    <span class="port-dot"></span>${esc(label)}
  </span>`;
}

function renderActions() {
  if (!actionsRef) return;
  const count = state.selected.size;
  actionsRef.innerHTML = `
    <span class="topbar-stat"><strong>${state.pipeline.filter((stage) => stage.enabled).length}</strong> enabled stage${state.pipeline.filter((stage) => stage.enabled).length === 1 ? "" : "s"}</span>
    <button class="btn btn-primary" type="button" id="designRun" ${count ? "" : "disabled"}>
      Run selected${count ? ` (${count})` : ""}
    </button>`;
  $("#designRun")?.addEventListener("click", () => {
    const check = validatePipeline();
    if (!check.ok) {
      toast(check.message, "error", 6500);
      return;
    }
    state.pendingRun = { mode: "selected" };
    window.location.hash = "#/run";
  });
}

function catalogItemHtml(op) {
  const accepts = (op.accepts || []).map((item) => portBadge(item.port, portLabel(item.port))).join(" ");
  const produces = (op.provides || [op.produces])
    .filter(Boolean)
    .map((port) => portBadge(port, portLabel(port)))
    .join(" ");
  const extra =
    op.category === "feature"
      ? `<div class="catalog-ports"><span class="mini-label">families</span>${(op.families || [])
          .map((family) => `<span class="mini-tag">${esc(family.name)}</span>`)
          .join("")}</div>`
      : "";
  return `<div class="catalog-item">
    <div class="catalog-item-body">
      <div class="catalog-item-name">${esc(op.name)}</div>
      <div class="catalog-item-desc">${esc(op.description)}</div>
      <div class="catalog-ports"><span class="mini-label">IN</span>${accepts}<span class="mini-label">OUT</span>${produces}</div>
      ${extra}
    </div>
    <button class="add-btn" type="button" data-op="${esc(op.id)}" title="Add ${esc(op.short_name || op.name)}">+</button>
  </div>`;
}

function renderCatalog() {
  if (!state.catalog) return;
  const query = state.design.search.trim().toLowerCase();
  const match = (op) =>
    !query ||
    op.name.toLowerCase().includes(query) ||
    (op.short_name || "").toLowerCase().includes(query) ||
    (op.description || "").toLowerCase().includes(query) ||
    op.id.toLowerCase().includes(query);
  const groups = [
    ["preprocessing", "Preprocessing", "pre"],
    ["segmentation", "Segmentation", "seg"],
    ["feature", "Feature extraction", "feat"],
  ];
  const container = $("#catalog");
  if (!container) return;
  container.innerHTML = groups
    .map(([key, title, cls]) => {
      const ops = key === "feature" ? [state.catalog.feature] : state.catalog[key] || [];
      const filtered = ops.filter(match);
      return `<details class="catalog-group" ${key === "preprocessing" ? "open" : ""}>
        <summary>
          <span class="catalog-title"><span class="type-swatch type-${cls}"></span>${title}<span class="count-pill">${filtered.length}</span></span>
        </summary>
        <div class="catalog-list">${filtered.map(catalogItemHtml).join("") || `<div class="small muted catalog-none">No matching operations.</div>`}</div>
      </details>`;
    })
    .join("");
  container.querySelectorAll("[data-op]").forEach((button) => {
    button.addEventListener("click", () => addOperation(button.dataset.op));
  });
}

function addOperation(opId) {
  const op = getOp(opId);
  if (!op) return;
  if (op.category === "feature" && state.pipeline.some((stage) => stage.category === "feature")) {
    toast("Feature extraction is already in the pipeline.", "info");
    return;
  }
  const stage = makeStage(op);
  state.pipeline.push(stage);
  notify();
  renderAll();
  const card = $(`[data-uid="${stage.uid}"]`);
  card?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderFlow() {
  const host = $("#flowStrip");
  if (!host) return;
  const nodes = [];
  nodes.push(`<button class="flow-node flow-original" type="button" data-flow-target="original">
    <span class="flow-node-kicker">SOURCE</span>
    <strong>Original image</strong>
    <span class="flow-node-sub">untouched dataset image</span>
  </button>`);
  let lastEnabled = null;
  state.pipeline.forEach((stage, index) => {
    const resolution = resolveForUi(stage, index);
    const port = resolution.ok ? resolution.port : "invalid";
    nodes.push(`<div class="flow-arrow ${resolution.ok ? "" : "is-bad"}">
      <span>${esc(resolution.ok ? resolution.portLabel || portLabel(port) : "no input")}</span>
      <i>→</i>
    </div>`);
    const outputs = outputPorts(stage);
    nodes.push(`<button class="flow-node type-${categoryClass(stage.category)}${stage.enabled ? "" : " is-disabled"}${resolution.ok ? "" : " is-bad"}" type="button" data-flow-target="${esc(stage.uid)}">
      <span class="flow-node-top"><span class="flow-index">${index + 1}</span><span class="flow-node-kicker">${esc(categoryLabel(stage.category))}</span></span>
      <strong>${esc(stageShortName(stage))}</strong>
      <span class="flow-ports">${outputs.map((item) => portBadge(item.port, item.label)).join("")}</span>
      ${stage.enabled ? "" : `<span class="flow-node-sub">disabled · skipped</span>`}
    </button>`);
    if (stage.enabled && resolution.ok) lastEnabled = stage;
  });
  nodes.push(`<div class="flow-arrow"><span>final</span><i>→</i></div>`);
  nodes.push(`<div class="flow-node flow-final" data-flow-target="final">
    <span class="flow-node-kicker">RESULT</span>
    <strong>${esc(lastEnabled ? `${stageShortName(lastEnabled)} output` : "Original image")}</strong>
    <span class="flow-node-sub">${lastEnabled ? "last successful visual output" : "no enabled stage yet"}</span>
  </div>`);
  host.innerHTML = nodes.join("");
  host.querySelectorAll("[data-flow-target]").forEach((button) => {
    button.addEventListener("click", () => {
      const target = button.dataset.flowTarget;
      if (target === "original" || target === "final") return;
      const card = $(`[data-uid="${target}"]`);
      if (card) {
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.add("is-highlight");
        window.setTimeout(() => card.classList.remove("is-highlight"), 1300);
      }
    });
  });
}

function parseParamValue(spec, raw) {
  const text = String(raw ?? "").trim();
  if (spec.type === "int" || spec.type === "float") {
    if (text === "") return { ok: false, error: "Required" };
    const value = Number(text);
    if (Number.isNaN(value) || !Number.isFinite(value)) return { ok: false, error: "Not a number" };
    if (spec.type === "int" && !Number.isInteger(value)) return { ok: false, error: "Integer only" };
    if (spec.min !== undefined && value < spec.min) return { ok: false, error: `Min ${spec.min}` };
    if (spec.max !== undefined && value > spec.max) return { ok: false, error: `Max ${spec.max}` };
    return { ok: true, value };
  }
  if (spec.type === "int_tuple") {
    const parts = text.split(/[\s,]+/).filter(Boolean);
    if (parts.length !== spec.length) return { ok: false, error: `Need ${spec.length} numbers` };
    const values = [];
    for (const part of parts) {
      const value = Number(part);
      if (!Number.isInteger(value)) return { ok: false, error: "Integers only" };
      if (spec.min !== undefined && value < spec.min) return { ok: false, error: `Min ${spec.min}` };
      if (spec.max !== undefined && value > spec.max) return { ok: false, error: `Max ${spec.max}` };
      values.push(value);
    }
    return { ok: true, value: values };
  }
  if (spec.type === "select") {
    if (!spec.choices.includes(text)) return { ok: false, error: "Invalid choice" };
    return { ok: true, value: text };
  }
  return { ok: true, value: text };
}

function buildParam(spec, values, onChange) {
  const wrap = document.createElement("label");
  wrap.className = "param";
  const label = document.createElement("span");
  label.className = "param-label";
  label.textContent = spec.label;
  wrap.appendChild(label);

  let input;
  let range = null;
  const isNumber = spec.type === "int" || spec.type === "float";
  if (spec.type === "select") {
    input = document.createElement("select");
    spec.choices.forEach((choice) => {
      const option = document.createElement("option");
      option.value = choice;
      option.textContent = choice;
      input.appendChild(option);
    });
    input.value = values[spec.key];
  } else if (isNumber) {
    const row = document.createElement("div");
    row.className = "param-number-row";
    if (spec.min !== undefined && spec.max !== undefined) {
      range = document.createElement("input");
      range.type = "range";
      range.min = spec.min;
      range.max = spec.max;
      range.step = spec.step ?? (spec.type === "int" ? 1 : 0.1);
      range.value = values[spec.key];
      row.appendChild(range);
    }
    input = document.createElement("input");
    input.type = "number";
    if (spec.min !== undefined) input.min = spec.min;
    if (spec.max !== undefined) input.max = spec.max;
    input.step = spec.step ?? (spec.type === "int" ? 1 : 0.1);
    input.value = values[spec.key];
    input.className = "param-number";
    row.appendChild(input);
    wrap.appendChild(row);
  } else {
    input = document.createElement("input");
    input.type = "text";
    input.value = Array.isArray(values[spec.key]) ? values[spec.key].join(", ") : values[spec.key];
    wrap.appendChild(input);
  }
  if (!isNumber) wrap.appendChild(input);
  input.setAttribute("aria-label", spec.label);
  if (spec.help) {
    const help = document.createElement("span");
    help.className = "param-help";
    help.textContent = spec.help;
    wrap.appendChild(help);
  }
  const error = document.createElement("span");
  error.className = "param-error";
  wrap.appendChild(error);

  const apply = () => {
    const parsed = parseParamValue(spec, input.value);
    if (parsed.ok) {
      values[spec.key] = parsed.value;
      wrap.classList.remove("is-invalid");
      error.textContent = "";
      if (range) range.value = parsed.value;
    } else {
      wrap.classList.add("is-invalid");
      error.textContent = parsed.error;
    }
    if (parsed.ok) onChange();
    renderActions();
  };
  if (spec.type === "select") {
    input.addEventListener("change", apply);
  } else {
    input.addEventListener("input", apply);
    input.addEventListener("change", apply);
  }
  if (range) {
    range.addEventListener("input", () => {
      input.value = range.value;
      apply();
    });
  }
  return wrap;
}

function buildParamsGrid(schema, values, onChange) {
  const grid = document.createElement("div");
  grid.className = "params-grid";
  (schema || []).forEach((spec) => grid.appendChild(buildParam(spec, values, onChange)));
  return grid;
}

function buildFeatureFamilies(stage) {
  const container = document.createElement("div");
  container.className = "family-list";
  const featureOp = state.catalog.feature;
  stage.families.forEach((config, index) => {
    const family = featureOp.families.find((item) => item.id === config.id);
    if (!family) return;
    const item = document.createElement("div");
    item.className = "family-item";
    const head = document.createElement("div");
    head.className = "family-head";
    const rank = stage.families.slice(0, index).filter((entry) => entry.enabled).length + 1;
    head.innerHTML = `
      <label class="family-check">
        <input type="checkbox" ${config.enabled ? "checked" : ""} aria-label="Enable ${esc(family.name)}">
        <span>${esc(family.name)}<span class="family-fn">${esc(family.function)}</span></span>
      </label>
      <span class="family-order">${config.enabled ? `#${rank}` : "off"}</span>
      <span class="family-move">
        <button type="button" data-role="family-up" title="Move earlier" ${index === 0 ? "disabled" : ""}>↑</button>
        <button type="button" data-role="family-down" title="Move later" ${index === stage.families.length - 1 ? "disabled" : ""}>↓</button>
      </span>`;
    item.appendChild(head);
    if (config.enabled) {
      const params = document.createElement("div");
      params.className = "family-params";
      params.appendChild(buildParamsGrid(family.params, config.params, refreshDerived));
      item.appendChild(params);
    }
    container.appendChild(item);

    head.querySelector('input[type="checkbox"]').addEventListener("change", (event) => {
      config.enabled = event.target.checked;
      notify();
      renderAll();
    });
    head.querySelector('[data-role="family-up"]').addEventListener("click", () => {
      if (index === 0) return;
      const [moved] = stage.families.splice(index, 1);
      stage.families.splice(index - 1, 0, moved);
      notify();
      renderAll();
    });
    head.querySelector('[data-role="family-down"]').addEventListener("click", () => {
      if (index === stage.families.length - 1) return;
      const [moved] = stage.families.splice(index, 1);
      stage.families.splice(index + 1, 0, moved);
      notify();
      renderAll();
    });
  });
  if (!stage.families.some((family) => family.enabled)) {
    const warning = document.createElement("p");
    warning.className = "feature-warning";
    warning.textContent = "Enable at least one family before running feature extraction.";
    container.appendChild(warning);
  }
  const note = document.createElement("p");
  note.className = "stage-note";
  note.textContent = "Family order is the concatenation order. With a SegResult input, the crop is SegResult.img and the mask is SegResult.G.";
  container.appendChild(note);
  return container;
}

function buildInputRow(stage, index) {
  const wrapper = document.createElement("div");
  wrapper.className = "input-row";
  const label = document.createElement("label");
  label.textContent = "Input source";
  wrapper.appendChild(label);
  const select = document.createElement("select");
  const prior = state.pipeline.slice(0, index);
  const options = [
    { value: "auto", label: "Auto — nearest compatible upstream output" },
    { value: "original", label: "Original image (untouched)" },
    ...prior.map((item, priorIndex) => ({
      value: item.uid,
      label: `${priorIndex + 1}. ${stageShortName(item)}${item.enabled ? "" : " (disabled)"}`,
    })),
  ];
  if (!options.some((option) => option.value === stage.input)) stage.input = "auto";
  options.forEach((option) => {
    const element = document.createElement("option");
    element.value = option.value;
    element.textContent = option.label;
    if (option.value === stage.input) element.selected = true;
    select.appendChild(element);
  });
  select.addEventListener("change", () => {
    stage.input = select.value;
    notify();
    renderAll();
  });
  wrapper.appendChild(select);
  return wrapper;
}

function buildIoStrip(stage, index) {
  const resolution = resolveForUi(stage, index);
  const op = getOp(stage);
  const inState = resolution.ok ? (resolution.warn ? "is-warn" : "is-ok") : "is-bad";
  const outputItems = outputPorts(stage);
  return `<div class="io-strip">
    <div class="io-box io-in ${inState}">
      <div class="io-box-head"><span class="io-label">IN</span>${resolution.ok ? portBadge(resolution.port, resolution.portLabel || portLabel(resolution.port)) : `<span class="port-pill port-invalid">no input</span>`}</div>
      <div class="io-main">${esc(resolution.ok ? resolution.sourceLabel : "No compatible source")}</div>
      <div class="io-state">${esc(resolution.ok ? (resolution.warn ? resolution.text : `${stage.input === "auto" ? "Auto" : "Explicit"} · ${resolution.text}`) : resolution.text)}</div>
    </div>
    <div class="io-arrow" aria-hidden="true">→</div>
    <div class="io-box io-out">
      <div class="io-box-head"><span class="io-label">OUT</span><span class="mini-label">${esc(op?.category === "feature" ? "feature family output" : "all ports")}</span></div>
      <div class="port-list">${outputItems.map((item) => portBadge(item.port, item.label, item.note)).join("") || `<span class="small muted">No declared outputs</span>`}</div>
      <div class="io-state">${esc(op?.function || "")}</div>
    </div>
  </div>`;
}

function buildStageCard(stage, index) {
  const op = getOp(stage);
  const cls = categoryClass(stage.category);
  const card = document.createElement("article");
  card.className = `stage-card type-${cls}${stage.enabled ? "" : " is-disabled"}`;
  card.dataset.uid = stage.uid;

  const header = document.createElement("div");
  header.className = "stage-head";
  header.draggable = true;
  header.innerHTML = `
    <span class="drag-handle" title="Drag to reorder" aria-hidden="true">⠿</span>
    <span class="stage-index">${index + 1}</span>
    <span class="stage-name" title="${esc(stage.label)}">${esc(stageShortName(stage))}</span>
    <span class="type-badge type-${cls}">${categoryLabel(stage.category)}</span>
    <label class="switch" title="${stage.enabled ? "Disable" : "Enable"} stage">
      <input type="checkbox" data-role="toggle" ${stage.enabled ? "checked" : ""} aria-label="Enable stage">
      <span></span>
    </label>
    <div class="stage-controls">
      <button type="button" data-role="reset" title="Reset parameters">↺</button>
      <button type="button" data-role="up" title="Move up" ${index === 0 ? "disabled" : ""}>↑</button>
      <button type="button" data-role="down" title="Move down" ${index === state.pipeline.length - 1 ? "disabled" : ""}>↓</button>
      <button type="button" data-role="remove" class="remove-btn" title="Remove stage">×</button>
    </div>`;
  card.appendChild(header);

  const body = document.createElement("div");
  body.className = "stage-body";
  body.innerHTML = `<p class="stage-desc">${esc(op ? op.description : "")}</p>${buildIoStrip(stage, index)}`;
  if (stage.category === "feature") {
    body.appendChild(buildFeatureFamilies(stage));
  } else if (op && op.params && op.params.length) {
    body.appendChild(buildParamsGrid(op.params, stage.params, refreshDerived));
  } else {
    const note = document.createElement("p");
    note.className = "stage-note";
    note.textContent = "This function exposes no configurable arguments in the implementation.";
    body.appendChild(note);
  }
  body.appendChild(buildInputRow(stage, index));
  if (op?.note) {
    const note = document.createElement("div");
    note.className = "stage-note";
    note.textContent = op.note;
    body.appendChild(note);
  }
  card.appendChild(body);

  header.querySelector('[data-role="toggle"]').addEventListener("change", (event) => {
    stage.enabled = event.target.checked;
    notify();
    renderAll();
  });
  header.querySelector('[data-role="reset"]').addEventListener("click", () => {
    const fresh = makeStage(op);
    stage.params = fresh.params;
    if (stage.category === "feature") stage.families = fresh.families;
    notify();
    renderAll();
    toast("Stage parameters reset to defaults.", "info");
  });
  header.querySelector('[data-role="up"]').addEventListener("click", () => {
    if (index === 0) return;
    const [moved] = state.pipeline.splice(index, 1);
    state.pipeline.splice(index - 1, 0, moved);
    notify();
    renderAll();
  });
  header.querySelector('[data-role="down"]').addEventListener("click", () => {
    if (index === state.pipeline.length - 1) return;
    const [moved] = state.pipeline.splice(index, 1);
    state.pipeline.splice(index + 1, 0, moved);
    notify();
    renderAll();
  });
  header.querySelector('[data-role="remove"]').addEventListener("click", () => {
    state.pipeline.splice(index, 1);
    notify();
    renderAll();
  });

  header.addEventListener("dragstart", (event) => {
    if (event.target.closest("button, input, select, label")) {
      event.preventDefault();
      return;
    }
    state.draggingUid = stage.uid;
    card.classList.add("is-dragging");
    event.dataTransfer.effectAllowed = "move";
    try {
      event.dataTransfer.setData("text/plain", stage.uid);
    } catch (_) {
      /* ignore */
    }
  });
  header.addEventListener("dragend", () => {
    state.draggingUid = null;
    card.classList.remove("is-dragging");
    $$(".stage-card.drop-target").forEach((node) => node.classList.remove("drop-target"));
  });
  card.addEventListener("dragover", (event) => {
    if (!state.draggingUid || state.draggingUid === stage.uid) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    card.classList.add("drop-target");
  });
  card.addEventListener("dragleave", (event) => {
    if (!card.contains(event.relatedTarget)) card.classList.remove("drop-target");
  });
  card.addEventListener("drop", (event) => {
    event.preventDefault();
    card.classList.remove("drop-target");
    const fromUid = state.draggingUid;
    if (!fromUid || fromUid === stage.uid) return;
    const fromIndex = state.pipeline.findIndex((item) => item.uid === fromUid);
    if (fromIndex < 0) return;
    const [moved] = state.pipeline.splice(fromIndex, 1);
    let targetIndex = state.pipeline.findIndex((item) => item.uid === stage.uid);
    if (targetIndex < 0) targetIndex = state.pipeline.length;
    const rect = card.getBoundingClientRect();
    if (event.clientY > rect.top + rect.height / 2) targetIndex += 1;
    state.pipeline.splice(targetIndex, 0, moved);
    state.draggingUid = null;
    notify();
    renderAll();
  });

  return card;
}

function renderPipeline() {
  const list = $("#pipelineList");
  if (!list) return;
  list.innerHTML = "";
  state.pipeline.forEach((stage, index) => list.appendChild(buildStageCard(stage, index)));
  const empty = $("#pipelineEmpty");
  if (empty) empty.hidden = state.pipeline.length > 0;
  const count = $("#pipelineCount");
  if (count) count.textContent = state.pipeline.length;
  const enabledCount = state.pipeline.filter((stage) => stage.enabled).length;
  const hint = $("#pipelineSummary");
  if (hint) {
    hint.textContent = state.pipeline.length
      ? `${state.pipeline.length} stage${state.pipeline.length === 1 ? "" : "s"} · ${enabledCount} enabled · runs from top to bottom`
      : "Add operations from the catalog to build a pipeline.";
  }
}

function renderPresetSelect() {
  const select = $("#presetSelect");
  if (!select) return;
  select.innerHTML = `<option value="">Load preset…</option>${state.presets
    .map(
      (preset, index) =>
        `<option value="${index}">${esc(preset.name)} (${preset.pipeline.length} stages)</option>`,
    )
    .join("")}`;
}

function refreshDerived() {
  saveState();
  renderFlow();
  renderActions();
  const summary = $("#pipelineSummary");
  if (summary) {
    const enabled = state.pipeline.filter((stage) => stage.enabled).length;
    summary.textContent = state.pipeline.length
      ? `${state.pipeline.length} stage${state.pipeline.length === 1 ? "" : "s"} · ${enabled} enabled · runs from top to bottom`
      : "Add operations from the catalog to build a pipeline.";
  }
}

function renderRunHint() {
  const hint = $("#designRunHint");
  if (!hint) return;
  const check = validatePipeline();
  const count = state.selected.size;
  if (!check.ok) {
    hint.innerHTML = `<span class="is-bad-text">${esc(check.message)}</span>`;
    return;
  }
  hint.textContent = count
    ? `${count} selected image${count === 1 ? "" : "s"} · ${state.pipeline.filter((stage) => stage.enabled).length} enabled stage${state.pipeline.filter((stage) => stage.enabled).length === 1 ? "" : "s"} will run.`
    : "Select images in Setup before running.";
}

function renderAll() {
  renderFlow();
  renderCatalog();
  renderPipeline();
  renderPresetSelect();
  renderRunHint();
  renderActions();
}

function bindPresetActions() {
  $("#catalogSearch")?.addEventListener("input", (event) => {
    state.design.search = event.target.value;
    renderCatalog();
  });
  $("#savePreset")?.addEventListener("click", () => {
    if (!state.pipeline.length) {
      toast("Add at least one stage before saving a preset.", "info");
      return;
    }
    const name = window.prompt("Preset name", `Pipeline ${state.presets.length + 1}`);
    if (!name) return;
    state.presets.push({ name: name.slice(0, 80), pipeline: clone(state.pipeline) });
    saveState();
    renderPresetSelect();
    toast("Pipeline preset saved.", "success");
  });
  $("#presetSelect")?.addEventListener("change", (event) => {
    const index = Number(event.target.value);
    if (event.target.value === "" || Number.isNaN(index)) return;
    const preset = state.presets[index];
    if (!preset) return;
    if (state.pipeline.length && !window.confirm(`Replace the current pipeline with “${preset.name}”?`)) {
      event.target.value = "";
      return;
    }
    state.pipeline = clone(preset.pipeline);
    buildCatalogSafe();
    notify();
    renderAll();
    toast(`Loaded preset “${preset.name}”.`, "success");
  });
  $("#exportPipeline")?.addEventListener("click", () => {
    downloadText(
      "pipeline-preset.json",
      JSON.stringify({ pipeline: state.pipeline, presets: state.presets }, null, 2),
    );
  });
  $("#importPipelineBtn")?.addEventListener("click", () => $("#importPipelineFile")?.click());
  $("#importPipelineFile")?.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      const pipeline = Array.isArray(parsed) ? parsed : parsed.pipeline;
      if (!Array.isArray(pipeline)) throw new Error("No pipeline array found.");
      const known = pipeline.every((stage) => getOp(stage?.operation));
      if (!known) throw new Error("The file contains an unknown operation.");
      if (state.pipeline.length && !window.confirm("Replace the current pipeline with the imported one?")) return;
      state.pipeline = pipeline;
      buildCatalogSafe();
      notify();
      renderAll();
      toast("Pipeline imported.", "success");
    } catch (error) {
      toast(`Could not import pipeline: ${error.message}`, "error", 6000);
    }
  });
  $("#starterBtn")?.addEventListener("click", () => {
    if (state.pipeline.length && !window.confirm("Replace the current pipeline with the starter pipeline?")) return;
    const starter = recommendedPipeline();
    if (!starter.length) {
      toast("The catalog is empty.", "error");
      return;
    }
    state.pipeline = starter;
    notify();
    renderAll();
    toast("Starter pipeline loaded: preprocess → segment → features.", "success");
  });
  $("#clearPipelineBtn")?.addEventListener("click", () => {
    if (!state.pipeline.length) return;
    if (!window.confirm("Remove every stage from the pipeline?")) return;
    state.pipeline = [];
    notify();
    renderAll();
  });
  $("#designRunBottom")?.addEventListener("click", () => {
    const check = validatePipeline();
    if (!check.ok) {
      toast(check.message, "error", 6500);
      return;
    }
    if (!state.selected.size) {
      toast("Select at least one image in Setup first.", "error");
      return;
    }
    state.pendingRun = { mode: "selected" };
    window.location.hash = "#/run";
  });
}

function buildCatalogSafe() {
  // Imported/preset stages may miss catalog-derived fields.
  applyCatalogToPipeline();
}

export function render(host, actions) {
  hostRef = host;
  actionsRef = actions;
  state.design.search = state.design.search || "";
  host.innerHTML = `
    <div class="design-layout">
      <aside class="panel catalog-panel">
        <div class="panel-head">
          <div>
            <h2>Operations</h2>
            <p class="panel-lede">Every block shows what it accepts and produces.</p>
          </div>
        </div>
        <input id="catalogSearch" class="text-input" type="search" placeholder="Search operations…" value="${esc(state.design.search)}" spellcheck="false">
        <div class="catalog" id="catalog"></div>
      </aside>

      <div class="design-canvas">
        <section class="panel flow-panel">
          <div class="panel-head compact-head">
            <div>
              <h2>Pipeline flow</h2>
              <p class="panel-lede">Live input/output resolution while you design. Disabled blocks are skipped.</p>
            </div>
            <span class="badge badge-neutral" id="pipelineCountBadge">${state.pipeline.length} stages</span>
          </div>
          <div class="flow-strip" id="flowStrip"></div>
        </section>

        <section class="panel builder-panel">
          <div class="panel-head compact-head">
            <div>
              <h2>Stages <span class="count-pill" id="pipelineCount">${state.pipeline.length}</span></h2>
              <p class="panel-lede" id="pipelineSummary"></p>
            </div>
            <div class="builder-actions">
              <button class="mini-btn" type="button" id="starterBtn" title="Load the recommended preprocessing → segmentation → feature pipeline">Starter</button>
              <button class="mini-btn" type="button" id="savePreset">Save preset</button>
              <select class="mini-select" id="presetSelect" aria-label="Load preset"></select>
              <button class="mini-btn" type="button" id="exportPipeline">Export</button>
              <button class="mini-btn" type="button" id="importPipelineBtn">Import</button>
              <input type="file" id="importPipelineFile" accept="application/json,.json" hidden>
              <button class="mini-btn mini-btn-danger" type="button" id="clearPipelineBtn">Clear</button>
            </div>
          </div>
          <div class="pipeline-list" id="pipelineList"></div>
          <div class="empty-state compact" id="pipelineEmpty">
            <strong>Your pipeline is empty.</strong>
            <span>Add operations from the catalog. A run with no stages stores only the original image.</span>
          </div>
          <div class="run-zone">
            <button class="btn btn-primary btn-run" type="button" id="designRunBottom">
              Run selected images
            </button>
            <p class="run-hint" id="designRunHint"></p>
          </div>
        </section>
      </div>
    </div>`;

  bindPresetActions();
  renderAll();
}
