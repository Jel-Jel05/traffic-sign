/* Application state, persistence, catalog model and design-time port resolution. */

import { api } from "./api.js";
import { clone, debounce } from "./ui.js";

const STORAGE_KEY = "traffic-sign-lab.v3";

export const PORT_LABELS = {
  image: "BGR image",
  segresult: "SegResult",
  colormaps: "colour maps",
  mask: "binary mask",
  points: "boundary points",
  model: "geometry model",
  maps: "float maps",
  features: "feature vector",
};

export function emptyBatch() {
  return {
    id: null,
    entries: [],
    running: false,
    stopRequested: false,
    startedAt: null,
    finishedAt: null,
    detailRel: null,
    compareStage: null,
    compareMode: "slider",
    selectionKey: null,
    error: null,
  };
}

function emptyHistory() {
  return {
    experiments: [],
    loading: false,
    current: null,
    tab: "runs",
    search: "",
    compare: { aExp: null, bExp: null, aStage: null, bStage: null },
  };
}

export const state = {
  catalog: null,
  opMap: {},
  config: null,
  dataset: {
    root: null,
    index: null,
    loadedRoot: null,
    loading: false,
    error: null,
  },
  selected: new Set(),
  pipeline: [],
  presets: [],
  activePage: "setup",
  pendingRun: null,
  setup: {
    search: "",
    classFilter: "all",
    sort: "name",
    page: 0,
    pageSize: 60,
    previewRel: null,
  },
  design: {
    search: "",
  },
  batch: emptyBatch(),
  history: emptyHistory(),
  metaCache: new Map(),
};

const persist = debounce(() => {
  const payload = {
    root: state.dataset.root,
    selected: Array.from(state.selected),
    pipeline: state.pipeline,
    presets: state.presets,
    setup: {
      search: state.setup.search,
      classFilter: state.setup.classFilter,
      sort: state.setup.sort,
    },
  };
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch (_) {
    /* Storage can be unavailable in private modes; the app still works. */
  }
}, 180);

export function saveState() {
  persist();
}

export function notify() {
  saveState();
  document.dispatchEvent(new CustomEvent("lab:state"));
}

export function loadSavedState() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const saved = JSON.parse(raw);
    if (saved && typeof saved === "object") {
      if (typeof saved.root === "string") state.dataset.root = saved.root;
      if (Array.isArray(saved.selected)) {
        state.selected = new Set(saved.selected.filter((rel) => typeof rel === "string"));
      }
      if (Array.isArray(saved.pipeline)) {
        state.pipeline = saved.pipeline.filter(
          (stage) => stage && typeof stage === "object" && typeof stage.operation === "string",
        );
      }
      if (Array.isArray(saved.presets)) {
        state.presets = saved.presets.filter(
          (preset) => preset && typeof preset.name === "string" && Array.isArray(preset.pipeline),
        );
      }
      if (saved.setup && typeof saved.setup === "object") {
        if (typeof saved.setup.search === "string") state.setup.search = saved.setup.search;
        if (typeof saved.setup.classFilter === "string") {
          state.setup.classFilter = saved.setup.classFilter;
        }
        if (typeof saved.setup.sort === "string") state.setup.sort = saved.setup.sort;
      }
    }
  } catch (_) {
    /* Ignore corrupt local storage. */
  }
}

export function buildOpMap(catalog) {
  state.catalog = catalog;
  state.opMap = {};
  if (!catalog) return;
  [...(catalog.preprocessing || []), ...(catalog.segmentation || []), catalog.feature]
    .filter(Boolean)
    .forEach((op) => {
      state.opMap[op.id] = op;
    });
  applyCatalogToPipeline();
}

export function applyCatalogToPipeline() {
  const kept = [];
  for (const stage of state.pipeline) {
    const op = state.opMap[stage.operation];
    if (!op) continue;
    stage.category = op.category;
    stage.label = op.name;
    stage.enabled = stage.enabled !== false;
    stage.input = typeof stage.input === "string" ? stage.input : "auto";
    stage.uid = stage.uid || newUid();
    if (op.category === "feature") {
      const families = Array.isArray(stage.families) ? stage.families : [];
      stage.families = (op.families || []).map((family) => {
        const existing = families.find((item) => item.id === family.id);
        return {
          id: family.id,
          enabled: existing ? !!existing.enabled : !!family.default_enabled,
          params: mergeDefaults(family.params, existing?.params),
        };
      });
      stage.params = {};
    } else {
      stage.params = mergeDefaults(op.params, stage.params);
      stage.families = null;
    }
    kept.push(stage);
  }
  state.pipeline = kept;
}

function mergeDefaults(schema, values) {
  const out = {};
  (schema || []).forEach((spec) => {
    if (values && Object.prototype.hasOwnProperty.call(values, spec.key)) {
      out[spec.key] = Array.isArray(values[spec.key])
        ? [...values[spec.key]]
        : values[spec.key];
    } else {
      out[spec.key] = Array.isArray(spec.default) ? [...spec.default] : spec.default;
    }
  });
  return out;
}

export function defaultsForSchema(schema) {
  return mergeDefaults(schema, null);
}

export function newUid() {
  return `stage-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

export function getOp(stageOrId) {
  if (!stageOrId) return null;
  const id = typeof stageOrId === "string" ? stageOrId : stageOrId.operation;
  return state.opMap[id] || null;
}

export function providesOf(op) {
  return op ? op.provides || (op.produces ? [op.produces] : []) : [];
}

export function acceptsOf(op) {
  return op ? (op.accepts || []).map((item) => item.port) : [];
}

export function firstCompatiblePort(stage, priorStage) {
  const accepted = acceptsOf(getOp(stage));
  const provides = providesOf(getOp(priorStage));
  return accepted.find((port) => provides.includes(port)) || null;
}

export function stageShortName(stage) {
  if (!stage) return "stage";
  const op = getOp(stage);
  return op?.short_name || op?.name || stage.label || stage.operation;
}

export function makeStage(op) {
  const stage = {
    uid: newUid(),
    category: op.category,
    operation: op.id,
    label: op.name,
    enabled: true,
    input: "auto",
    params: defaultsForSchema(op.params),
    families: null,
  };
  if (op.category === "feature") {
    stage.params = {};
    stage.families = (op.families || []).map((family) => ({
      id: family.id,
      enabled: !!family.default_enabled,
      params: defaultsForSchema(family.params),
    }));
  }
  return stage;
}

export function outputPorts(stage) {
  const op = getOp(stage);
  if (!op) return [];
  if (op.id === "segment") {
    return [
      { port: "segresult", label: "SegResult", note: "shape, colour, confidence, V, ring_vis" },
      { port: "image", label: "image (.img)", note: "128×128 working crop" },
      { port: "mask", label: "mask (.G)", note: "full geometric mask" },
      { port: "model", label: "geometry model", note: "circle / triangle / fallback" },
    ];
  }
  if (op.id === "color_maps") {
    return [
      { port: "colormaps", label: "redness map", note: "" },
      { port: "colormaps", label: "blueness map", note: "" },
    ];
  }
  if (op.category === "feature") {
    const enabled = (stage.families || []).filter((family) => family.enabled).map((family) => family.id);
    return [
      {
        port: "features",
        label: `feature vector${enabled.length ? ` · ${enabled.join(" + ")}` : ""}`,
        note: "JSON + CSV downloads",
      },
    ];
  }
  return providesOf(op).map((port) => ({ port, label: PORT_LABELS[port] || port, note: "" }));
}

function imageSizeForSource(source) {
  if (!source) return null;
  if (source.category === "original") return null;
  if (source.category === "preprocessing") {
    return { width: Number(source.params?.size) || 128, height: Number(source.params?.size) || 128 };
  }
  if (source.operation === "segment" || source.operation === "debug_overlay") {
    return { width: 128, height: 128 };
  }
  return null;
}

export function resolveForUi(stage, index) {
  const op = getOp(stage);
  if (!op) return { ok: false, text: "Unknown operation." };
  const accepted = acceptsOf(op);
  let source = null;
  let port = null;

  if (stage.input === "original") {
    source = { label: "Original image", uid: null, category: "original", operation: "original" };
    port = "image";
  } else if (stage.input === "auto") {
    const prior = state.pipeline.slice(0, index);
    for (let i = prior.length - 1; i >= 0; i -= 1) {
      const candidate = prior[i];
      if (!candidate.enabled) continue;
      const matched = firstCompatiblePort(stage, candidate);
      if (matched) {
        source = candidate;
        port = matched;
        break;
      }
    }
    if (!source && accepted.includes("image")) {
      source = { label: "Original image", uid: null, category: "original", operation: "original" };
      port = "image";
    }
    if (!source) {
      const labels = (op.accepts || []).map((item) => item.label).join(", ");
      return {
        ok: false,
        text: `No compatible upstream output. This stage accepts: ${labels}. Add the required operation above it.`,
      };
    }
  } else {
    source = state.pipeline.slice(0, index).find((item) => item.uid === stage.input) || null;
    if (!source) {
      return {
        ok: false,
        text: "The selected input stage is no longer above this stage. Choose Auto or another input.",
      };
    }
    if (!source.enabled) {
      return {
        ok: false,
        text: `The selected input stage “${stageShortName(source)}” is disabled and produces no output.`,
      };
    }
    port = firstCompatiblePort(stage, source);
    if (!port) {
      return {
        ok: false,
        text: `“${stageShortName(source)}” produces ${providesOf(getOp(source)).join(", ") || "no compatible port"}; this stage needs ${accepted.join(", ")}.`,
      };
    }
  }

  const accept = (op.accepts || []).find((item) => item.port === port) || {};
  const portText = accept.label || PORT_LABELS[port] || port;
  let text = `${stage.input === "auto" ? "Auto → " : "Input → "}${source.label || stageShortName(source)} · ${portText}`;
  let warn = false;

  if (stage.category === "feature") {
    const size = imageSizeForSource(source);
    if (size && (size.width !== 128 || size.height !== 128)) {
      return {
        ok: false,
        text: `FeatureSet requires a 128×128 crop, but this input is ${size.width}×${size.height}. Add preprocess(method="none", size=128) or segment() before feature extraction.`,
      };
    }
    if (!size) {
      warn = true;
      text += " · FeatureSet requires a 128×128 crop; the source size is checked at run time.";
    }
  }
  if (port === "image" && source.category === "segmentation") {
    warn = true;
    text += " · uses SegResult.img; SegResult.G becomes the feature mask downstream.";
  }
  if (port === "mask" && source.category === "segmentation") {
    warn = true;
    text += " · uses SegResult.G.";
  }
  if (port === "model" && source.category === "segmentation") {
    warn = true;
    text += " · uses SegResult.model.";
  }

  return {
    ok: true,
    warn,
    text,
    port,
    portLabel: portText,
    source,
    sourceLabel: source.label || stageShortName(source),
  };
}

export function selectedImages() {
  if (!state.dataset.index) return [];
  const wanted = state.selected;
  return state.dataset.index.images.filter((image) => wanted.has(image.rel));
}

export function datasetImage(rel) {
  return state.dataset.index?.images.find((image) => image.rel === rel) || null;
}

export function selectionKey() {
  return Array.from(state.selected).sort().join("|");
}

export function pipelinePayload() {
  return state.pipeline.map((stage) => {
    const base = {
      id: stage.uid,
      category: stage.category,
      operation: stage.operation,
      enabled: !!stage.enabled,
      input: stage.input,
    };
    if (stage.category === "feature") {
      base.families = (stage.families || [])
        .filter((family) => family.enabled)
        .map((family) => ({ id: family.id, params: clone(family.params) }));
    } else {
      base.params = clone(stage.params);
    }
    return base;
  });
}

export function validatePipeline() {
  if (!state.pipeline.length) return { ok: true, message: "" };
  for (let index = 0; index < state.pipeline.length; index += 1) {
    const stage = state.pipeline[index];
    if (!stage.enabled) continue;
    if (stage.category === "feature" && !(stage.families || []).some((family) => family.enabled)) {
      return {
        ok: false,
        message: `“${stageShortName(stage)}” needs at least one enabled feature family.`,
        stage,
      };
    }
    const resolution = resolveForUi(stage, index);
    if (!resolution.ok) {
      return {
        ok: false,
        message: `${stageShortName(stage)}: ${resolution.text}`,
        stage,
      };
    }
  }
  return { ok: true, message: "" };
}

export async function loadDataset({ force = false } = {}) {
  const root = state.dataset.root;
  if (!root) return false;
  if (
    !force &&
    state.dataset.index &&
    state.dataset.loadedRoot === state.dataset.index.root
  ) {
    return true;
  }
  state.dataset.loading = true;
  state.dataset.error = null;
  notify();
  try {
    const index = await api(`/api/dataset?root=${encodeURIComponent(root)}`);
    state.dataset.index = index;
    state.dataset.root = index.root;
    state.dataset.loadedRoot = index.root;
    state.dataset.loading = false;
    state.dataset.error = null;
    state.metaCache.clear();
    const known = new Set(index.images.map((image) => image.rel));
    state.selected = new Set(Array.from(state.selected).filter((rel) => known.has(rel)));
    state.setup.page = 0;
    if (state.setup.previewRel && !known.has(state.setup.previewRel)) {
      state.setup.previewRel = null;
    }
    notify();
    return true;
  } catch (error) {
    state.dataset.loading = false;
    state.dataset.index = null;
    state.dataset.loadedRoot = null;
    state.dataset.error = error;
    notify();
    throw error;
  }
}

export async function loadImageMeta(rel) {
  if (!rel || !state.dataset.index) return null;
  if (state.metaCache.has(rel)) return state.metaCache.get(rel);
  const promise = api(
    `/api/dataset/meta?root=${encodeURIComponent(state.dataset.index.root)}&rel=${encodeURIComponent(rel)}`,
  ).catch(() => null);
  state.metaCache.set(rel, promise);
  return promise;
}

export function recommendedPipeline() {
  const stages = [];
  const pre = (state.catalog?.preprocessing || []).find((op) => op.operation === "none");
  if (pre) stages.push(makeStage(pre));
  const segment = state.opMap.segment;
  if (segment) stages.push(makeStage(segment));
  if (state.catalog?.feature) stages.push(makeStage(state.catalog.feature));
  return stages;
}
