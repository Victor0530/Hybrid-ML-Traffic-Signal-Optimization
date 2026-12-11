/**
 * signal_nav — Streamlit custom component entry point.
 *
 * Contract (DESIGN.md §3/§6):
 *   args:  active "overview"|"live"|"forecast"|"results"|"method"|"data",
 *          compact bool, height number, theme "dark"
 *   value: a view string, sent when a lens or a pole plaque is clicked.
 *          green → "live", amber → "forecast", red → "results",
 *          HOME plaque → "overview", other plaques → "method"/"data".
 */
import { Streamlit } from "streamlit-component-lib";
import { createSignalScene, VIEW_KEYS, type SignalScene, type ViewKey } from "./scene";
import "./style.css";

interface NavArgs {
  active: ViewKey;
  compact: boolean;
  height?: number;
  theme: string;
}

const VIEW_INFO: Record<ViewKey, { name: string; desc: string; color: string }> = {
  live: { name: "Live run", desc: "Run a controller and watch the intersection", color: "#2BD576" },
  forecast: { name: "Forecast", desc: "Inspect the demand prediction", color: "#F5A623" },
  results: { name: "Results", desc: "Review the held-out evidence", color: "#FF4D4F" },
  overview: { name: "Home", desc: "The pole returns to the overview", color: "#22D3EE" },
  method: {
    name: "Method & notation",
    desc: "States, features and how the hybrid is built",
    color: "#22D3EE",
  },
  data: {
    name: "Data & artifacts",
    desc: "Dataset, split and saved outputs",
    color: "#22D3EE",
  },
};

const KEY_MAP: Record<string, ViewKey> = {
  "0": "overview",
  "1": "live",
  "2": "forecast",
  "3": "results",
  "4": "method",
  "5": "data",
};

const host = document.getElementById("scene-host")!;
const tooltip = document.getElementById("tooltip")!;
const tooltipName = tooltip.querySelector<HTMLElement>(".t-name")!;
const tooltipDesc = tooltip.querySelector<HTMLElement>(".t-desc")!;
const fallback = document.getElementById("fallback")!;
const labelButtons = Array.from(document.querySelectorAll<HTMLButtonElement>(".view-label"));
const fallbackButtons = Array.from(document.querySelectorAll<HTMLButtonElement>(".fallback-btn"));

function isViewKey(value: unknown): value is ViewKey {
  return typeof value === "string" && (VIEW_KEYS as string[]).includes(value);
}

function parseArgs(raw: Record<string, unknown> | undefined | null): NavArgs {
  const args = raw ?? {};
  const compact = args.compact === true || args.compact === "true";
  const heightNum = Number(args.height);
  return {
    active: isViewKey(args.active) ? args.active : "overview",
    compact,
    height: Number.isFinite(heightNum) && heightNum > 0 ? heightNum : undefined,
    theme: typeof args.theme === "string" ? args.theme : "dark",
  };
}

/* ---- Reduced motion ------------------------------------------------------ */
const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
let reducedMotion = motionQuery.matches;

/* ---- Runtime grain (procedural, no external image) ----------------------- */
function paintGrain(): void {
  const el = document.getElementById("grain");
  if (!el) return;
  const c = document.createElement("canvas");
  c.width = c.height = 72;
  const ctx = c.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(72, 72);
  for (let i = 0; i < img.data.length; i += 4) {
    const v = 110 + Math.random() * 90;
    img.data[i] = v;
    img.data[i + 1] = v;
    img.data[i + 2] = v;
    img.data[i + 3] = Math.random() * 22;
  }
  ctx.putImageData(img, 0, 0);
  el.style.backgroundImage = `url(${c.toDataURL()})`;
}
paintGrain();

/* ---- Scene --------------------------------------------------------------- */
let scene: SignalScene | null = null;
let currentArgs: NavArgs = { active: "overview", compact: false, theme: "dark" };
let disabled = false;

/* Streamlit mode vs standalone preview (opened directly, e.g. for design
   review). In preview, selections update the local active state instead of
   posting a component value. */
const standalone = window.parent === window;
let previewMode = standalone;
let gotRenderEvent = false;
let lastFrameHeight = -1;
let pendingSend = 0;

function sendValue(view: ViewKey): void {
  if (previewMode) {
    applyArgs({ ...currentArgs, active: view });
    return;
  }
  Streamlit.setComponentValue(view);
}

function select(view: ViewKey): void {
  if (disabled) return;
  scene?.pulse(view);
  window.clearTimeout(pendingSend);
  // let the click pulse land before the rerun swaps the frame
  pendingSend = window.setTimeout(() => sendValue(view), reducedMotion ? 0 : 210);
}

function showTooltip(view: ViewKey | null, x: number, y: number): void {
  if (!view) {
    tooltip.classList.remove("show");
    return;
  }
  const info = VIEW_INFO[view];
  tooltipName.textContent = info.name;
  tooltipName.style.color = info.color;
  tooltipDesc.textContent = info.desc;
  tooltip.classList.add("show");
  const w = tooltip.offsetWidth;
  const h = tooltip.offsetHeight;
  const maxX = Math.max(host.clientWidth - w - 8, 8);
  const maxY = Math.max(host.clientHeight - h - 8, 8);
  tooltip.style.transform = `translate(${Math.min(x + 16, maxX)}px, ${Math.min(y + 16, maxY)}px)`;
}

function updatePressed(): void {
  for (const btn of labelButtons) {
    btn.setAttribute("aria-pressed", String(btn.dataset.view === currentArgs.active));
  }
}

function applyArgs(args: NavArgs): void {
  currentArgs = args;
  scene?.setActive(args.active);
  scene?.setCompact(args.compact);
  document.body.classList.toggle("compact", args.compact);
  updatePressed();

  // Frame height comes ONLY from args — never from measured content, so the
  // iframe can never enter a resize feedback loop.
  if (!previewMode) {
    const desired = Math.round(Math.min(Math.max(args.height ?? (args.compact ? 220 : 420), 140), 1000));
    if (desired !== lastFrameHeight) {
      lastFrameHeight = desired;
      Streamlit.setFrameHeight(desired);
    }
  }
}

scene = createSignalScene({
  host,
  labels: {
    overview: labelButtons.find((b) => b.dataset.view === "overview")!,
    live: labelButtons.find((b) => b.dataset.view === "live")!,
    forecast: labelButtons.find((b) => b.dataset.view === "forecast")!,
    results: labelButtons.find((b) => b.dataset.view === "results")!,
    method: labelButtons.find((b) => b.dataset.view === "method")!,
    data: labelButtons.find((b) => b.dataset.view === "data")!,
  },
  onPick: (view) => select(view),
  onHover: (view, x, y, pointerType) => {
    if (pointerType === "touch") return;
    showTooltip(view, x, y);
  },
});

if (!scene) {
  document.body.classList.add("no-scene");
  fallback.hidden = false;
}
scene?.setReducedMotion(reducedMotion);

motionQuery.addEventListener("change", (e) => {
  reducedMotion = e.matches;
  scene?.setReducedMotion(reducedMotion);
});

/* ---- Buttons (visible labels + fallback chips) --------------------------- */
for (const btn of [...labelButtons, ...fallbackButtons]) {
  const view = btn.dataset.view;
  if (!isViewKey(view)) continue;
  btn.addEventListener("click", () => select(view));
  btn.addEventListener("pointerenter", () => scene?.setHover(view));
  btn.addEventListener("pointerleave", () => scene?.setHover(null));
  btn.addEventListener("focus", () => scene?.setHover(view));
  btn.addEventListener("blur", () => scene?.setHover(null));
}

/* ---- Keyboard: 1/2/3 select views, 0 goes home --------------------------- */
window.addEventListener("keydown", (e) => {
  if (e.altKey || e.ctrlKey || e.metaKey) return;
  const target = e.target as HTMLElement | null;
  if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) return;
  const view = KEY_MAP[e.key];
  if (view) {
    e.preventDefault();
    select(view);
  }
});

/* ---- Streamlit protocol --------------------------------------------------- */
if (!standalone) {
  Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, (event: Event) => {
    const detail = (event as CustomEvent).detail as
      | { args?: Record<string, unknown>; disabled?: boolean }
      | undefined;
    gotRenderEvent = true;
    previewMode = false;
    disabled = detail?.disabled === true;
    for (const btn of [...labelButtons, ...fallbackButtons]) btn.disabled = disabled;
    applyArgs(parseArgs(detail?.args));
  });
  Streamlit.setComponentReady();

  // Defensive: if the host never talks to us (e.g. opened inside a plain
  // iframe), fall back to preview so the component is never a blank box.
  window.setTimeout(() => {
    if (!gotRenderEvent) {
      previewMode = true;
      applyArgs(parseArgs(null));
    }
  }, 2500);
} else {
  // Standalone preview: ?active=live&compact=1&height=420
  const params = new URLSearchParams(window.location.search);
  const height = Number(params.get("height"));
  applyArgs({
    active: isViewKey(params.get("active")) ? (params.get("active") as ViewKey) : "overview",
    compact: params.get("compact") === "1",
    height: Number.isFinite(height) && height > 0 ? height : undefined,
    theme: "dark",
  });
}

window.addEventListener("pagehide", () => scene?.dispose());
