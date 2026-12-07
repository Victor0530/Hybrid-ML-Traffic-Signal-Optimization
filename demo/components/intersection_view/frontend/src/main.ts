/**
 * intersection_view — Streamlit custom component entry point.
 *
 * Contract:
 *   args: lanes (static geometry), lanes_key, mode "live"|"still",
 *         frame (latest slim frame or null), job_id, badge "live"|"replay",
 *         caption, duration, height, focus
 *   value: none — this component is a display surface. The server drives
 *         pacing (about 1 Hz); the canvas interpolates between frames so the
 *         picture stays steady instead of flashing on every update.
 */
import { Streamlit } from "streamlit-component-lib";
import {
  IntersectionRenderer,
  interpolateVehicles,
  phaseLabel,
  type Frame,
  type Lane,
} from "./render";
import "./style.css";

interface PlayerArgs {
  lanes: Lane[];
  lanesKey: string;
  mode: "live" | "still";
  frame: Frame | null;
  jobId: string;
  badge: "live" | "replay";
  caption: string;
  duration: number;
  height: number;
  focus: number;
}

const DEFAULT_HEIGHT = 620;
const INTERP_MS = 900;

const badgeEl = document.getElementById("badge")!;
const captionEl = document.getElementById("caption")!;
const phaseEl = document.getElementById("phase")!;
const progressEl = document.getElementById("progress")!;
const progressFill = document.getElementById("progress-fill")!;
const progressText = document.getElementById("progress-text")!;
const mQueue = document.getElementById("m-queue")!;
const mWaiting = document.getElementById("m-waiting")!;
const mThroughput = document.getElementById("m-throughput")!;
const mClock = document.getElementById("m-clock")!;
const canvas = document.getElementById("scene") as HTMLCanvasElement;

const standalone = window.parent === window;
let previewMode = standalone;
let gotRenderEvent = false;
let lastFrameHeight = -1;

const renderer = new IntersectionRenderer(canvas);

let currentArgs: PlayerArgs = {
  lanes: [],
  lanesKey: "",
  mode: "live",
  frame: null,
  jobId: "",
  badge: "live",
  caption: "",
  duration: 300,
  height: DEFAULT_HEIGHT,
  focus: 70,
};
let lanesKey = "";
let jobId = "";
let prevFrame: Frame | null = null;
let nextFrame: Frame | null = null;
let frameAt = 0;

function parseArgs(raw: Record<string, unknown> | undefined | null): PlayerArgs {
  const args = raw ?? {};
  const heightNum = Number(args.height);
  const durationNum = Number(args.duration);
  const focusNum = Number(args.focus);
  const frame = (args.frame ?? null) as Frame | null;
  return {
    lanes: Array.isArray(args.lanes) ? (args.lanes as Lane[]) : [],
    lanesKey: typeof args.lanes_key === "string" ? args.lanes_key : "",
    mode: args.mode === "still" ? "still" : "live",
    frame: frame && typeof frame === "object" ? frame : null,
    jobId: typeof args.job_id === "string" ? args.job_id : "",
    badge: args.badge === "replay" ? "replay" : "live",
    caption: typeof args.caption === "string" ? args.caption : "",
    duration: Number.isFinite(durationNum) && durationNum > 0 ? durationNum : 300,
    height: Number.isFinite(heightNum) && heightNum > 0 ? heightNum : DEFAULT_HEIGHT,
    focus: Number.isFinite(focusNum) && focusNum > 0 ? focusNum : 70,
  };
}

function sum(values: number[] | undefined): number {
  if (!Array.isArray(values)) return 0;
  let total = 0;
  for (const value of values) total += Number(value) || 0;
  return total;
}

function paintFrameInfo(frame: Frame | null, complete: boolean): void {
  const duration = currentArgs.duration;
  if (!frame) {
    mQueue.textContent = "—";
    mWaiting.textContent = "—";
    mThroughput.textContent = "—";
    mClock.textContent = "—";
    phaseEl.textContent = "Waiting for the first SUMO step…";
    progressFill.style.width = "0%";
    progressEl.setAttribute("aria-valuenow", "0");
    progressText.textContent = currentArgs.badge === "replay" ? "Loading replay…" : "Starting SUMO…";
    return;
  }
  const t = Math.max(Number(frame.t) || 0, 0);
  const queues = sum(frame.queues);
  const waiting = sum(frame.waiting);
  const arrived = Number(frame.arrived_total) || 0;
  const throughput = (arrived / Math.max(t, 1)) * 3600;
  mQueue.textContent = `${queues.toFixed(0)} veh`;
  mWaiting.textContent = `${waiting.toFixed(0)} s`;
  mThroughput.textContent = `${throughput.toFixed(0)} veh/h`;
  mClock.textContent = `${t.toFixed(0)} s`;
  const count = Array.isArray(frame.vehicles) ? frame.vehicles.length : 0;
  phaseEl.textContent = `${phaseLabel(Number(frame.phase) || 0)} · ${count} vehicles on the network`;
  const pct = complete ? 100 : Math.min((t / duration) * 100, 100);
  progressFill.style.width = `${pct.toFixed(1)}%`;
  progressEl.setAttribute("aria-valuenow", pct.toFixed(0));
  progressText.textContent = complete
    ? "Episode complete"
    : `${currentArgs.badge === "replay" ? "Replay" : "SUMO"} t=${t.toFixed(0)}s / ${duration}s`;
}

function applyArgs(args: PlayerArgs): void {
  currentArgs = args;

  if (args.lanesKey !== lanesKey) {
    lanesKey = args.lanesKey;
    renderer.setLanes(args.lanes, args.focus);
  }
  if (args.jobId !== jobId) {
    jobId = args.jobId;
    prevFrame = null;
    nextFrame = null;
  }

  badgeEl.textContent = args.badge === "replay" ? "REPLAY" : "LIVE";
  badgeEl.className = `badge badge-${args.badge}`;
  captionEl.textContent = args.caption;
  document.body.classList.toggle("still", args.mode === "still");

  const frame = args.frame;
  if (args.mode === "still") {
    prevFrame = null;
    nextFrame = frame;
    frameAt = performance.now() - INTERP_MS;
    paintFrameInfo(frame, true);
  } else {
    if (frame && (!nextFrame || frame.t !== nextFrame.t)) {
      prevFrame = nextFrame;
      nextFrame = frame;
      frameAt = performance.now();
    }
    paintFrameInfo(frame, false);
  }

  if (!previewMode) {
    const desired = Math.round(Math.min(Math.max(args.height, 200), 1200));
    if (desired !== lastFrameHeight) {
      lastFrameHeight = desired;
      Streamlit.setFrameHeight(desired);
    }
  }
}

/* ---- Animation loop: interpolate between 1 Hz frames ---------------------- */
let raf = 0;
let running = false;
let inView = true;

function tick(): void {
  raf = requestAnimationFrame(tick);
  const k = nextFrame ? (performance.now() - frameAt) / INTERP_MS : 1;
  renderer.draw(interpolateVehicles(prevFrame, nextFrame, k));
}

function start(): void {
  if (running || document.hidden || !inView) return;
  running = true;
  raf = requestAnimationFrame(tick);
}

function stop(): void {
  running = false;
  cancelAnimationFrame(raf);
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
  else start();
});

const observer = new IntersectionObserver((entries) => {
  inView = entries.some((entry) => entry.isIntersecting);
  if (inView) start();
  else stop();
});
observer.observe(document.getElementById("app")!);

const resizeObserver = new ResizeObserver(() => {
  renderer.resize();
  const k = nextFrame ? (performance.now() - frameAt) / INTERP_MS : 1;
  renderer.draw(interpolateVehicles(prevFrame, nextFrame, k));
});
resizeObserver.observe(document.getElementById("stage")!);

renderer.resize();
applyArgs(currentArgs);
start();

/* ---- Streamlit protocol --------------------------------------------------- */
if (!standalone) {
  Streamlit.events.addEventListener(Streamlit.RENDER_EVENT, (event: Event) => {
    const detail = (event as CustomEvent).detail as
      | { args?: Record<string, unknown>; disabled?: boolean }
      | undefined;
    gotRenderEvent = true;
    previewMode = false;
    applyArgs(parseArgs(detail?.args));
  });
  Streamlit.setComponentReady();

  // Defensive: if the host never talks to us, stay usable as a preview.
  window.setTimeout(() => {
    if (!gotRenderEvent) {
      previewMode = true;
      applyArgs(parseArgs(null));
    }
  }, 2500);
} else {
  const params = new URLSearchParams(window.location.search);
  const height = Number(params.get("height"));
  applyArgs(
    parseArgs({
      height: Number.isFinite(height) && height > 0 ? height : undefined,
      mode: params.get("mode") === "still" ? "still" : "live",
    })
  );
}

/* QA hook for the standalone verification script (not used by Streamlit). */
(window as unknown as Record<string, unknown>).__intersection = {
  setArgs: (raw: Record<string, unknown>) => applyArgs(parseArgs(raw)),
  getState: () => ({
    mode: currentArgs.mode,
    jobId: currentArgs.jobId,
    frameT: nextFrame?.t ?? null,
    vehicleCount: nextFrame?.vehicles?.length ?? 0,
    queue: mQueue.textContent,
    waiting: mWaiting.textContent,
    throughput: mThroughput.textContent,
    clock: mClock.textContent,
    phase: phaseEl.textContent,
    progress: progressText.textContent,
    badge: badgeEl.textContent,
  }),
};

window.addEventListener("pagehide", () => {
  stop();
  observer.disconnect();
  resizeObserver.disconnect();
});