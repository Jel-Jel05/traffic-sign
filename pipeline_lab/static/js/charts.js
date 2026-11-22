/* Canvas renderers for ring validity, histograms and feature sparklines. */

function setupCanvas(canvas, cssHeight) {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(60, canvas.clientWidth || canvas.parentElement?.clientWidth || 220);
  const height = cssHeight || canvas.clientHeight || 90;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const context = canvas.getContext("2d");
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { context, width, height };
}

export function drawRingChart(canvas, weights, sectorCount) {
  const { context, width, height } = setupCanvas(canvas, canvas.clientWidth || 150);
  const cx = width / 2;
  const cy = height / 2;
  const outer = Math.min(width, height) / 2 - 4;
  const inner = outer * 0.56;
  context.clearRect(0, 0, width, height);
  const values = Array.isArray(weights) ? weights : [];
  const count = Math.max(1, sectorCount || values.length || 24);
  for (let i = 0; i < count; i += 1) {
    const weight = Number(values[i] ?? 0);
    const clamped = Math.max(0, Math.min(1, weight));
    const angle = (i / count) * Math.PI * 2 - Math.PI / 2;
    const next = ((i + 1) / count) * Math.PI * 2 - Math.PI / 2;
    const hue = 4 + clamped * 135;
    context.beginPath();
    context.arc(cx, cy, outer, angle, next);
    context.arc(cx, cy, inner, next, angle, true);
    context.closePath();
    context.fillStyle = `hsl(${hue} 72% ${42 + clamped * 12}%)`;
    context.fill();
    context.strokeStyle = "rgba(255,255,255,.55)";
    context.lineWidth = 0.6;
    context.stroke();
  }
  const mean = values.length
    ? values.reduce((sum, value) => sum + Number(value || 0), 0) / values.length
    : 0;
  context.fillStyle = "#0f172a";
  context.font = "700 15px ui-monospace, monospace";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(mean.toFixed(2), cx, cy - 4);
  context.fillStyle = "#64748b";
  context.font = "600 8px ui-sans-serif, system-ui, sans-serif";
  context.fillText("mean", cx, cy + 10);
}

const PALETTE = {
  R: "#dc2626",
  G: "#16a34a",
  B: "#2563eb",
  H: "#d97706",
  S: "#db2777",
  V: "#475569",
  L: "#475569",
  a: "#a21caf",
  b: "#ca8a04",
};

export function drawHistogram(canvas, values, label) {
  const { context, width, height } = setupCanvas(canvas, 92);
  const data = (values || []).map((value) => Number(value) || 0);
  context.clearRect(0, 0, width, height);
  const pad = { left: 5, right: 5, top: 7, bottom: 15 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const max = Math.max(1e-9, ...data);
  const color = PALETTE[label] || "#2563eb";
  const barW = plotW / Math.max(1, data.length);
  context.fillStyle = color;
  data.forEach((value, index) => {
    const h = (value / max) * plotH;
    context.fillRect(pad.left + index * barW, pad.top + plotH - h, Math.max(0.7, barW - 0.6), h);
  });
  context.strokeStyle = "#e2e8f0";
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(pad.left, pad.top + plotH + 0.5);
  context.lineTo(width - pad.right, pad.top + plotH + 0.5);
  context.stroke();
  context.fillStyle = "#64748b";
  context.font = "9px ui-monospace, monospace";
  context.textAlign = "left";
  context.fillText(`${label} · max ${max.toPrecision(3)}`, pad.left, height - 3);
}

export function drawSparkline(canvas, values) {
  const { context, width, height } = setupCanvas(canvas, 78);
  const data = (values || []).map((value) => Number(value) || 0);
  context.clearRect(0, 0, width, height);
  if (!data.length) return;
  const scaled = data.map((value) => Math.sign(value) * Math.sqrt(Math.abs(value)));
  const min = Math.min(...scaled);
  const max = Math.max(...scaled);
  const span = max - min || 1;
  const pad = 8;
  context.beginPath();
  scaled.forEach((value, index) => {
    const x = pad + (index / Math.max(1, scaled.length - 1)) * (width - pad * 2);
    const y = height - pad - ((value - min) / span) * (height - pad * 2);
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  context.strokeStyle = "#0f766e";
  context.lineWidth = 1.4;
  context.stroke();
  context.lineTo(width - pad, height - pad);
  context.lineTo(pad, height - pad);
  context.closePath();
  context.fillStyle = "rgba(15, 118, 110, 0.08)";
  context.fill();
}

export function drawAllCharts(host) {
  if (!host) return;
  host.querySelectorAll('[data-chart="hist"]').forEach((canvas) => {
    try {
      drawHistogram(canvas, JSON.parse(canvas.dataset.values || "[]"), canvas.dataset.label || "");
    } catch (_) {
      /* A malformed chart must never break the page. */
    }
  });
  host.querySelectorAll('[data-chart="spark"]').forEach((canvas) => {
    try {
      drawSparkline(canvas, JSON.parse(canvas.dataset.values || "[]"));
    } catch (_) {
      /* ignore */
    }
  });
  host.querySelectorAll('[data-chart="ring"]').forEach((canvas) => {
    try {
      drawRingChart(
        canvas,
        JSON.parse(canvas.dataset.values || "[]"),
        Number(canvas.dataset.sectors || 24),
      );
    } catch (_) {
      /* ignore */
    }
  });
}
