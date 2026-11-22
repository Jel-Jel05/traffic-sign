/* Shared DOM, formatting and overlay helpers. No framework, no build step. */

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

export const esc = (value) =>
  String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);

export const clone = (value) => JSON.parse(JSON.stringify(value));

export function debounce(fn, wait = 120) {
  let timer = null;
  return (...args) => {
    if (timer) window.clearTimeout(timer);
    timer = window.setTimeout(() => fn(...args), wait);
  };
}

export function fmtMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const n = Number(ms);
  if (n < 1) return `${n.toFixed(2)} ms`;
  if (n < 1000) return `${n.toFixed(0)} ms`;
  return `${(n / 1000).toFixed(2)} s`;
}

export function fmtBytes(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function fmtDate(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatNumber(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return String(value);
  if (Number.isInteger(value)) return String(value);
  if (Math.abs(value) >= 100) return value.toFixed(1);
  if (Math.abs(value) >= 1) return value.toFixed(3);
  return value.toFixed(5);
}

export function downloadText(filename, text, mime = "application/json") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function datasetUrl(kind, root, rel, size) {
  const query = new URLSearchParams({ root: String(root || ""), rel: String(rel || "") });
  if (kind === "thumb") query.set("size", String(size || 160));
  return `/api/dataset/${kind}?${query.toString()}`;
}

export function toast(message, kind = "info", duration = 3800) {
  const host = $("#toastHost");
  if (!host) return;
  const node = document.createElement("div");
  node.className = `toast toast-${kind}`;
  node.innerHTML = `<span class="toast-dot"></span><span>${esc(message)}</span>`;
  host.appendChild(node);
  window.setTimeout(() => {
    node.style.opacity = "0";
    node.style.transform = "translateY(6px)";
    window.setTimeout(() => node.remove(), 220);
  }, duration);
}

let busyDepth = 0;

export function setBusy(busy, text) {
  const overlay = $("#busyOverlay");
  if (!overlay) return;
  if (busy) busyDepth += 1;
  else busyDepth = Math.max(0, busyDepth - 1);
  if (busy) {
    overlay.hidden = false;
    if (text) $("#busyText").textContent = text;
  } else if (busyDepth === 0) {
    overlay.hidden = true;
  }
}

function ensureModal() {
  let modal = $("#imageModal");
  if (!modal) {
    modal = document.createElement("div");
    modal.id = "imageModal";
    modal.className = "modal";
    modal.hidden = true;
    modal.innerHTML = `
      <div class="modal-backdrop" data-close-modal></div>
      <div class="modal-card" role="dialog" aria-modal="true" aria-labelledby="modalCaption">
        <div class="modal-head">
          <span id="modalCaption">Image</span>
          <button class="icon-btn" id="modalClose" type="button" aria-label="Close image viewer">
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m5 5 10 10M15 5 5 15" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>
          </button>
        </div>
        <div class="modal-image-wrap"><img id="modalImg" alt=""></div>
      </div>`;
    document.body.appendChild(modal);
  }
  return modal;
}

export function openImageModal(url, label) {
  if (!url) return;
  const modal = ensureModal();
  $("#modalImg").src = url;
  $("#modalImg").alt = label || "Image";
  $("#modalCaption").textContent = label || "Image";
  modal.hidden = false;
  document.body.style.overflow = "hidden";
}

export function closeImageModal() {
  const modal = $("#imageModal");
  if (!modal) return;
  modal.hidden = true;
  $("#modalImg")?.removeAttribute("src");
  document.body.style.overflow = "";
}

export function bindGlobalOverlays() {
  document.addEventListener("click", (event) => {
    if (event.target.closest("[data-close-modal]")) closeImageModal();
    if (event.target.closest("#modalClose")) closeImageModal();
    const imageButton = event.target.closest("[data-open-image]");
    if (imageButton) {
      openImageModal(imageButton.dataset.openImage, imageButton.dataset.imageLabel);
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeImageModal();
      document.querySelector(".folder-modal")?.remove();
    }
  });
}

export function statusBadge(status) {
  const map = {
    success: ["badge-ok", "success"],
    ok: ["badge-ok", "ok"],
    error: ["badge-error", "error"],
    running: ["badge-info", "running"],
    ready: ["badge-neutral", "ready"],
    queued: ["badge-neutral", "queued"],
    disabled: ["badge-neutral", "disabled"],
  };
  const [cls, label] = map[status] || ["badge-neutral", status || "—"];
  return `<span class="badge ${cls}">${esc(label)}</span>`;
}

export function categoryClass(category) {
  return category === "preprocessing" ? "pre" : category === "segmentation" ? "seg" : "feat";
}

export function categoryLabel(category) {
  return category === "preprocessing"
    ? "Preprocessing"
    : category === "segmentation"
      ? "Segmentation"
      : "Feature extraction";
}

export function portLabel(port) {
  return (
    {
      image: "BGR image",
      segresult: "SegResult",
      colormaps: "colour maps",
      mask: "binary mask",
      points: "boundary points",
      model: "geometry model",
      maps: "float maps",
      features: "feature vector",
    }[port] || port
  );
}

export function emptyState(title, text, large = false) {
  return `<div class="empty-state${large ? " large" : ""}">
    <div class="empty-graphic" aria-hidden="true">
      <svg viewBox="0 0 64 64"><rect x="8" y="10" width="48" height="36" rx="4" fill="none" stroke="currentColor" stroke-width="2"/><path d="M8 38l12-10 9 7 8-6 19 13" fill="none" stroke="currentColor" stroke-width="2"/><circle cx="22" cy="21" r="4" fill="none" stroke="currentColor" stroke-width="2"/><path d="M20 54h24" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
    </div>
    <strong>${esc(title)}</strong>
    <span>${esc(text)}</span>
  </div>`;
}
