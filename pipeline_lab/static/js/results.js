/* Shared result rendering for the Run and History pages. */

import {
  esc,
  fmtMs,
  formatNumber,
  categoryClass,
  categoryLabel,
  statusBadge,
  portLabel,
  fmtDate,
} from "./ui.js";

export function stagePreview(stage) {
  if (!stage) return null;
  if (stage.primary) return stage.primary;
  const outputs = stage.outputs || [];
  const imageOutput = outputs.find((item) => item.url && /\.(png|jpe?g)$/i.test(item.url));
  if (imageOutput) return imageOutput.url;
  const image = (stage.images || []).find((item) => item.url);
  if (image) return image.url;
  const fields = stage.segmentation?.fields || {};
  return fields.overlay || fields.img || fields.G || null;
}

export function imageStages(manifest) {
  return (manifest?.stages || [])
    .filter((stage) => stage.status === "success" && stagePreview(stage))
    .map((stage) => ({
      id: stage.stage_id,
      order: stage.order,
      label: stage.short_name || stage.label,
      url: stagePreview(stage),
      time: stage.duration_ms,
    }));
}

export function finalOutput(manifest) {
  if (manifest?.final?.url) return manifest.final;
  const stages = imageStages(manifest);
  if (stages.length) {
    const last = stages[stages.length - 1];
    return { url: last.url, label: `${last.label} output`, stage_id: last.id, order: last.order };
  }
  return {
    url: manifest?.original?.url,
    label: "Original image",
    stage_id: "original",
    order: 0,
  };
}

function stageOutputData(stage) {
  const images = [];
  const files = [];
  const seen = new Set();

  const add = (entry) => {
    if (!entry.url || seen.has(entry.url)) return;
    seen.add(entry.url);
    if (/\.(png|jpe?g)$/i.test(entry.url)) {
      images.push(entry);
    } else {
      files.push(entry);
    }
  };

  (stage.outputs || []).forEach((entry) => {
    add({ url: entry.url, label: entry.label || portLabel(entry.port), port: entry.port });
  });
  (stage.images || []).forEach((entry) => {
    add({ url: entry.url, label: entry.label || entry.kind || "output", port: entry.key });
  });
  const fields = stage.segmentation?.fields || {};
  const fieldLabels = {
    overlay: "Original + G overlay",
    img: "SegResult.img",
    G: "G mask",
    inner: "inner mask",
    V: "V validity map",
    gray_norm: "gray_norm",
  };
  Object.entries(fields).forEach(([key, url]) => {
    if (url) add({ url, label: fieldLabels[key] || key, port: key });
  });
  if (stage.feature) {
    if (stage.feature.vector_url) add({ url: stage.feature.vector_url, label: "feature vector JSON", port: "features" });
    if (stage.feature.csv_url) add({ url: stage.feature.csv_url, label: "feature vector CSV", port: "features" });
  }
  if (stage.segmentation?.model_url) {
    add({ url: stage.segmentation.model_url, label: "geometry model JSON", port: "model" });
  }
  if (stage.metrics?.model_url) {
    add({ url: stage.metrics.model_url, label: "geometry model JSON", port: "model" });
  }
  return { images, files };
}

function renderInputBlock(stage) {
  const input = stage.input || {};
  if (input.url) {
    return `<div class="step-col">
      <div class="step-col-label">IN</div>
      <button class="thumb" type="button" data-open-image="${esc(input.url)}" data-image-label="Input · ${esc(input.label || "stage input")}">
        <img src="${esc(input.url)}" alt="Input" loading="lazy">
      </button>
      <div class="thumb-caption" title="${esc(input.note || "")}">${esc(input.label || "input")} · ${esc(input.port_label || portLabel(input.port))}</div>
      ${input.note ? `<div class="thumb-note">${esc(input.note)}</div>` : ""}
    </div>`;
  }
  return `<div class="step-col">
    <div class="step-col-label">IN</div>
    <div class="structured-input">
      <strong>${esc(input.port_label || portLabel(input.port) || "structured input")}</strong>
      <span>${esc(input.label || "")}</span>
    </div>
    ${input.note ? `<div class="thumb-note">${esc(input.note)}</div>` : ""}
  </div>`;
}

function renderMetrics(metrics) {
  const entries = Object.entries(metrics || {}).filter(([key, value]) => {
    if (key === "ring_vis" || key === "model_url" || key === "model") return false;
    return value !== null && value !== undefined;
  });
  if (!entries.length) return "";
  return `<div class="metric-chips">${entries
    .map(([key, value]) => {
      let text;
      if (typeof value === "boolean") text = value ? "true" : "false";
      else if (typeof value === "number") text = formatNumber(value);
      else if (Array.isArray(value)) text = `[${value.join(", ")}]`;
      else if (typeof value === "object") text = JSON.stringify(value);
      else text = String(value);
      return `<span class="chip"><span class="k">${esc(key)}</span><span class="v">${esc(text)}</span></span>`;
    })
    .join("")}</div>`;
}

function renderOutputs(stage) {
  const { images, files } = stageOutputData(stage);
  const imageHtml = images
    .slice(0, 10)
    .map(
      (entry) => `<div class="output-tile">
        <button class="thumb" type="button" data-open-image="${esc(entry.url)}" data-image-label="${esc(entry.label)}">
          <img src="${esc(entry.url)}" alt="${esc(entry.label)}" loading="lazy">
        </button>
        <div class="thumb-caption">${esc(entry.label)}</div>
      </div>`,
    )
    .join("");
  const fileHtml = files
    .map(
      (entry) => `<a class="file-link" href="${esc(entry.url)}" target="_blank" rel="noopener">
        <span class="file-dot"></span>${esc(entry.label)}
      </a>`,
    )
    .join("");
  const ring = stage.segmentation?.ring_vis?.length
    ? `<div class="mini-ring">
        <canvas data-chart="ring" data-values="${esc(JSON.stringify(stage.segmentation.ring_vis))}" data-sectors="${Number(stage.segmentation.ring_sectors || 24)}" aria-label="Ring validity chart"></canvas>
        <span>ring_vis · ${Number(stage.segmentation.ring_sectors || 24)} sectors</span>
      </div>`
    : "";
  return `<div class="step-col step-outputs">
    <div class="step-col-label">OUT</div>
    ${imageHtml ? `<div class="output-grid">${imageHtml}</div>` : `<div class="structured-input muted">No visual output</div>`}
    ${fileHtml ? `<div class="file-links">${fileHtml}</div>` : ""}
    ${ring}
  </div>`;
}

function renderStageOperation(stage) {
  const badges = [];
  if (stage.feature) {
    badges.push(
      `<span class="chip"><span class="k">features</span><span class="v">${stage.feature.total}</span></span>`,
      `<span class="chip"><span class="k">families</span><span class="v">${esc((stage.feature.families || []).map((family) => family.id).join(" + ") || "—")}</span></span>`,
    );
  }
  if (stage.segmentation) {
    const confidence = Number(stage.segmentation.confidence || 0);
    badges.push(
      `<span class="chip"><span class="k">shape</span><span class="v">${esc(stage.segmentation.shape)}</span></span>`,
      `<span class="chip"><span class="k">colour</span><span class="v">${esc(stage.segmentation.color)}</span></span>`,
      `<span class="chip ${confidence > 0 ? "good" : "bad"}"><span class="k">confidence</span><span class="v">${confidence.toFixed(3)}</span></span>`,
    );
  }
  const params = stage.params && Object.keys(stage.params).length
    ? `<details class="raw-details compact"><summary>Parameters</summary><pre class="raw-json">${esc(JSON.stringify(stage.params, null, 2))}</pre></details>`
    : "";
  return `<div class="step-col step-operation">
    <div class="step-col-label">OPERATION</div>
    <div class="operation-name">${esc(stage.short_name || stage.label)}</div>
    <div class="operation-desc">${esc(stage.category === "feature" ? "FeatureSet.extract_features() on the resolved crop and mask." : (stage.label || ""))}</div>
    ${badges.length ? `<div class="metric-chips">${badges.join("")}</div>` : ""}
    ${params}
  </div>`;
}

export function renderStageRecord(stage) {
  const head = `<div class="step-head">
    <span class="result-order">${stage.order}</span>
    <div class="step-title">
      <strong>${esc(stage.short_name || stage.label)}</strong>
      <span class="step-sub">${esc(categoryLabel(stage.category))} · ${esc(stage.operation)}</span>
    </div>
    <span class="type-badge type-${categoryClass(stage.category)}">${esc(categoryLabel(stage.category))}</span>
    <div class="step-right">
      ${statusBadge(stage.status)}
      <span class="step-time">${stage.status === "disabled" ? "not executed" : fmtMs(stage.duration_ms)}</span>
    </div>
  </div>`;

  if (stage.status === "disabled") {
    return `<section class="step-card status-disabled">${head}
      <div class="step-body"><div class="result-note">Disabled in the pipeline; the engine skipped it. Auto input resolution also ignores it.</div></div>
    </section>`;
  }

  if (stage.status === "error") {
    const error = stage.error || {};
    return `<section class="step-card status-error">${head}
      <div class="step-body">
        <div class="error-block">
          <strong>${esc(error.message || "Stage failed.")}</strong>
          ${error.details ? `<div>${esc(error.details)}</div>` : ""}
          ${error.suggestion ? `<div class="suggestion"><strong>Suggestion:</strong> ${esc(error.suggestion)}</div>` : ""}
        </div>
        ${stage.params && Object.keys(stage.params).length ? `<details class="raw-details"><summary>Parameters</summary><pre class="raw-json">${esc(JSON.stringify(stage.params, null, 2))}</pre></details>` : ""}
      </div>
    </section>`;
  }

  const notes = (stage.notes || [])
    .map((note) => `<div class="result-note">${esc(note)}</div>`)
    .join("");
  return `<section class="step-card status-success">${head}
    <div class="step-body">
      <div class="step-io">
        ${renderInputBlock(stage)}
        <div class="step-arrow" aria-hidden="true">→</div>
        ${renderStageOperation(stage)}
        <div class="step-arrow" aria-hidden="true">→</div>
        ${renderOutputs(stage)}
      </div>
      ${renderMetrics(stage.metrics)}
      ${notes}
    </div>
  </section>`;
}

function comparisonStage(manifest, selectedId) {
  const stages = imageStages(manifest);
  return stages.find((stage) => stage.id === selectedId) || stages[stages.length - 1] || finalOutput(manifest);
}

export function renderComparison(manifest, selectedId, mode = "slider", options = {}) {
  const stages = imageStages(manifest);
  const selected = comparisonStage(manifest, selectedId);
  const originalUrl = manifest.original?.url || "";
  const finalUrl = selected?.url || originalUrl;
  const selector = stages.length
    ? `<label class="inline-field"><span>Output</span>
        <select data-compare-stage>
          ${stages
            .map(
              (stage) =>
                `<option value="${esc(stage.id)}" ${stage.id === selected?.id ? "selected" : ""}>${stage.order}. ${esc(stage.label)}</option>`,
            )
            .join("")}
        </select>
      </label>`
    : "";
  const originalMeta = `${manifest.original?.width || "?"}×${manifest.original?.height || "?"}`;
  const finalLabel = selected?.label || "Final output";
  return `<section class="panel compare-card">
    <div class="compare-head">
      <div>
        <h2>Original vs ${esc(options.title || "final output")}</h2>
        <p class="panel-lede">Drag the divider to compare the untouched dataset image with the selected pipeline output.</p>
      </div>
      <div class="compare-actions">
        ${selector}
        <div class="segmented" role="group" aria-label="Comparison layout">
          <button type="button" data-compare-mode="slider" class="${mode === "slider" ? "is-active" : ""}">Slider</button>
          <button type="button" data-compare-mode="side" class="${mode === "side" ? "is-active" : ""}">Side by side</button>
        </div>
      </div>
    </div>
    ${
      mode === "side"
        ? `<div class="cmp-side-grid">
            <div class="cmp-side-panel">
              <div class="cmp-side-head"><strong>Original</strong><span>${esc(originalMeta)} · untouched</span></div>
              <button class="cmp-side-img" type="button" data-open-image="${esc(originalUrl)}" data-image-label="Original">
                <img src="${esc(originalUrl)}" alt="Original" loading="lazy">
              </button>
            </div>
            <div class="cmp-side-panel">
              <div class="cmp-side-head"><strong>${esc(finalLabel)}</strong><span>${selected?.order ? `stage ${selected.order}` : "final"}</span></div>
              <button class="cmp-side-img" type="button" data-open-image="${esc(finalUrl)}" data-image-label="${esc(finalLabel)}">
                <img src="${esc(finalUrl)}" alt="${esc(finalLabel)}" loading="lazy">
              </button>
            </div>
          </div>`
        : `<div class="cmp-frame" data-cmp-frame>
            <img class="cmp-base" src="${esc(originalUrl)}" alt="Original">
            <img class="cmp-overlay" src="${esc(finalUrl)}" alt="${esc(finalLabel)}" style="clip-path: inset(0 50% 0 0)">
            <span class="cmp-tag cmp-tag-left">Original</span>
            <span class="cmp-tag cmp-tag-right">${esc(finalLabel)}</span>
            <div class="cmp-divider" data-cmp-divider style="left:50%"></div>
          </div>
          <input class="cmp-range" type="range" min="0" max="100" value="50" data-cmp-range aria-label="Comparison divider">`
    }
    <div class="compare-foot">
      <span class="muted small">${esc(finalLabel)} · ${selected?.order ? `stage ${selected.order}` : "original"}</span>
      <span class="muted small">${mode === "side" ? "Two independent views" : "Drag the slider or use arrow keys"}</span>
    </div>
  </section>`;
}

function renderFeatureExplorer(manifest) {
  const stages = (manifest.stages || []).filter((stage) => stage.status === "success" && stage.feature);
  if (!stages.length) return "";
  let counter = 0;
  const sections = stages
    .map((stage) => {
      const feature = stage.feature;
      const overview = `<div class="feature-overview">
        <div class="summary-card"><div class="k">Total features</div><div class="v">${feature.total}</div></div>
        <div class="summary-card"><div class="k">Vector shape</div><div class="v">[${(feature.shape || []).join(", ")}]</div></div>
        <div class="summary-card"><div class="k">Extraction time</div><div class="v">${fmtMs(feature.duration_ms)}</div></div>
        <div class="summary-card"><div class="k">Crop</div><div class="v">${(feature.crop_size || []).join("×")}</div></div>
        <div class="summary-card"><div class="k">Masks</div><div class="v">${feature.masks_supported ? "SegResult.G" : "none"}</div></div>
      </div>`;

      const families = (feature.families || [])
        .map((family) => {
          let viz = `<div class="small muted">No family-specific visualisation. The vector slice and statistics are shown above.</div>`;
          if (family.viz?.type === "hist") {
            viz = `<div class="chart-grid">${(family.viz.channels || [])
              .map(
                (channel, index) =>
                  `<div class="chart-box"><div class="chart-title">${esc(channel.label)} channel</div><canvas data-chart="hist" data-label="${esc(channel.label)}" data-values="${esc(JSON.stringify(channel.values || []))}" aria-label="${esc(family.name)} ${esc(channel.label)}"></canvas></div>`,
              )
              .join("")}</div>
              <div class="small muted">Colour space: ${esc(family.viz.color_space)} · normalisation: ${esc(family.viz.norm)}</div>`;
          } else if (family.viz?.type === "image") {
            viz = `<div class="hog-vis-wrap"><button class="thumb" type="button" data-open-image="${esc(family.viz.url)}" data-image-label="${esc(family.viz.label)}" style="border:0;border-radius:0"><img src="${esc(family.viz.url)}" alt="${esc(family.viz.label)}" loading="lazy"></button></div>`;
          } else if (family.viz_error) {
            viz = `<div class="result-note">Visualisation unavailable: ${esc(family.viz_error)}</div>`;
          }
          const stats = family.stats || {};
          return `<div class="family-block">
            <div class="family-block-head">
              <strong>${esc(family.name)}</strong>
              <span class="metric-chips">
                <span class="chip"><span class="k">count</span><span class="v">${family.count}</span></span>
                <span class="chip"><span class="k">slice</span><span class="v">${family.start}:${family.stop}</span></span>
                <span class="chip"><span class="k">min</span><span class="v">${formatNumber(stats.min ?? 0)}</span></span>
                <span class="chip"><span class="k">max</span><span class="v">${formatNumber(stats.max ?? 0)}</span></span>
                <span class="chip"><span class="k">mean</span><span class="v">${formatNumber(stats.mean ?? 0)}</span></span>
                <span class="chip"><span class="k">std</span><span class="v">${formatNumber(stats.std ?? 0)}</span></span>
              </span>
            </div>
            <div class="family-block-body">${viz}
              <details class="raw-details"><summary>Family parameters</summary><pre class="raw-json">${esc(JSON.stringify(family.params || {}, null, 2))}</pre></details>
            </div>
          </div>`;
        })
        .join("");

      const stats = feature.stats || {};
      const sparkId = `spark-${counter}`;
      const vector = `<div class="vector-wrap">
        <div class="vector-head">
          <strong>Feature vector</strong>
          <div class="vector-actions">
            ${feature.vector_url ? `<a class="btn btn-secondary" href="${esc(feature.vector_url)}" target="_blank" rel="noopener">Download JSON</a>` : ""}
            ${feature.csv_url ? `<a class="btn btn-secondary" href="${esc(feature.csv_url)}" target="_blank" rel="noopener">Download CSV</a>` : ""}
          </div>
        </div>
        <div class="metric-chips">
          <span class="chip"><span class="k">length</span><span class="v">${feature.total}</span></span>
          <span class="chip"><span class="k">min</span><span class="v">${formatNumber(stats.min ?? 0)}</span></span>
          <span class="chip"><span class="k">max</span><span class="v">${formatNumber(stats.max ?? 0)}</span></span>
          <span class="chip"><span class="k">mean</span><span class="v">${formatNumber(stats.mean ?? 0)}</span></span>
          <span class="chip"><span class="k">std</span><span class="v">${formatNumber(stats.std ?? 0)}</span></span>
          <span class="chip"><span class="k">l2</span><span class="v">${formatNumber(stats.l2 ?? 0)}</span></span>
        </div>
        <canvas class="sparkline" data-chart="spark" data-spark-id="${sparkId}" data-values="${esc(JSON.stringify(feature.sample || []))}" aria-label="Sampled feature vector"></canvas>
        <div class="small muted">Sparkline: deterministic ${(feature.sample || []).length}-point sample of the vector.</div>
      </div>`;
      counter += 1;
      return `<section class="feature-section">
        <div class="feature-section-head">
          <div>
            <h3>Feature Explorer <span class="badge badge-info">stage ${stage.order}</span></h3>
            <p class="small muted">${esc(feature.note || "")}</p>
          </div>
          <span class="badge badge-neutral">${fmtMs(stage.duration_ms)}</span>
        </div>
        ${overview}
        ${families}
        ${vector}
      </section>`;
    })
    .join("");
  return `<section class="panel feature-explorer"><div class="panel-head"><h2>Feature Explorer</h2><p class="panel-lede">Vector slices, statistics, histograms, HOG visualisation and downloads.</p></div>${sections}</section>`;
}

export function renderManifestDetail(manifest, options = {}) {
  const summary = manifest.summary || {};
  const stages = manifest.stages || [];
  const dataset = manifest.dataset || {};
  const batch = manifest.batch || {};
  const header = `<div class="detail-head">
    ${options.back !== false ? `<button class="btn btn-secondary btn-small" type="button" data-result-back>← Back</button>` : ""}
    <div class="detail-title">
      <strong>${esc(dataset.name || manifest.filename || manifest.id)}</strong>
      <span>${esc(dataset.rel || manifest.filename || "")}</span>
    </div>
    <div class="detail-chips">
      ${dataset.class_name ? `<span class="chip"><span class="k">class</span><span class="v">${esc(dataset.class_name)}</span></span>` : ""}
      <span class="chip"><span class="k">image</span><span class="v">${manifest.original?.width || "?"}×${manifest.original?.height || "?"}</span></span>
      <span class="chip"><span class="k">batch</span><span class="v">${batch.total ? `${batch.index}/${batch.total}` : "single"}</span></span>
      <span class="chip"><span class="k">created</span><span class="v">${esc(fmtDate(manifest.created_at))}</span></span>
      <span class="badge badge-info">${esc(manifest.id)}</span>
    </div>
  </div>`;

  const summaryBar = `<div class="summary-bar">
    <div class="summary-card"><div class="k">Stages</div><div class="v">${stages.length}</div></div>
    <div class="summary-card"><div class="k">Success</div><div class="v ok">${summary.success ?? 0}</div></div>
    <div class="summary-card"><div class="k">Errors</div><div class="v ${(summary.errors ?? 0) ? "bad" : ""}">${summary.errors ?? 0}</div></div>
    <div class="summary-card"><div class="k">Disabled</div><div class="v">${summary.disabled ?? 0}</div></div>
    <div class="summary-card"><div class="k">Total time</div><div class="v">${fmtMs(summary.total_ms)}</div></div>
  </div>`;

  return `${header}
    ${summaryBar}
    ${renderComparison(manifest, options.compareStageId, options.compareMode || "slider")}
    <div class="timeline-head"><h2>Pipeline steps</h2><span class="muted small">Input → operation → outputs for every block</span></div>
    <div class="step-list">${stages.map(renderStageRecord).join("")}</div>
    ${renderFeatureExplorer(manifest)}`;
}

export function bindComparison(host, manifest, onChange) {
  const select = host.querySelector("[data-compare-stage]");
  if (select) {
    select.addEventListener("change", () => onChange({ stageId: select.value }));
  }
  host.querySelectorAll("[data-compare-mode]").forEach((button) => {
    button.addEventListener("click", () => onChange({ mode: button.dataset.compareMode }));
  });
  const range = host.querySelector("[data-cmp-range]");
  if (range) {
    const frame = host.querySelector("[data-cmp-frame]");
    const overlay = frame?.querySelector(".cmp-overlay");
    const divider = frame?.querySelector("[data-cmp-divider]");
    const update = () => {
      const value = Number(range.value);
      if (overlay) overlay.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
      if (divider) divider.style.left = `${value}%`;
    };
    range.addEventListener("input", update);
    update();
  }
}
