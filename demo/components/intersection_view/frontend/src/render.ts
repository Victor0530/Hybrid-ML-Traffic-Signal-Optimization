/**
 * intersection_view — steady 2.5D intersection renderer.
 *
 * Plain 2D canvas: no WebGL context is created here, so live updates can never
 * exhaust the browser's WebGL context pool (which previously froze the 3D
 * signal). Lane geometry arrives once per session; vehicle frames arrive about
 * once per second and are interpolated client-side for smooth motion.
 */

export interface Vehicle {
  id: string;
  x: number;
  y: number;
  edge: string;
  speed?: number;
}

export interface Frame {
  t: number;
  phase: number;
  queues: number[];
  waiting: number[];
  arrived_total: number;
  vehicles: Vehicle[];
}

export interface Lane {
  edge: string;
  approach: string;
  incoming: boolean;
  shape: [number, number][];
  width: number;
}

export const APPROACH_COLORS: Record<string, string> = {
  north: "#22D3EE",
  south: "#2BD576",
  east: "#F5A623",
  west: "#A78BFA",
};

export const PHASE_LABELS: Record<number, string> = {
  0: "NS through",
  1: "NS through yellow",
  2: "NS protected left",
  3: "NS left yellow",
  4: "EW through",
  5: "EW through yellow",
  6: "EW protected left",
  7: "EW left yellow",
};

export function phaseLabel(phase: number): string {
  return PHASE_LABELS[phase] ?? `Phase ${phase}`;
}

export function approachOf(edge: string): string {
  return edge ? edge.split("_", 1)[0] : "";
}

export interface DrawVehicle {
  x: number;
  y: number;
  edge: string;
  alpha: number;
}

export class IntersectionRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private lanes: Lane[] = [];
  private focus = 70;
  private width = 1;
  private height = 1;
  private dpr = 1;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable");
    this.ctx = ctx;
  }

  setLanes(lanes: Lane[], focus: number): void {
    this.lanes = lanes;
    this.focus = Math.max(focus, 10);
    this.draw([]);
  }

  resize(): void {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    this.width = Math.max(parent.clientWidth, 1);
    this.height = Math.max(parent.clientHeight, 1);
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  private sx(x: number): number {
    const scale = Math.min(this.width, this.height) / (2 * this.focus);
    return this.width / 2 + x * scale;
  }

  private sy(y: number): number {
    const scale = Math.min(this.width, this.height) / (2 * this.focus);
    return this.height / 2 - y * scale;
  }

  draw(vehicles: DrawVehicle[]): void {
    const ctx = this.ctx;
    const scale = Math.min(this.width, this.height) / (2 * this.focus);
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.fillStyle = "#0d151f";
    ctx.fillRect(0, 0, this.width, this.height);

    // Lane asphalt, then centre lines (same palette as the Plotly fallback).
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const lane of this.lanes) {
      if (lane.shape.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(this.sx(lane.shape[0][0]), this.sy(lane.shape[0][1]));
      for (let i = 1; i < lane.shape.length; i++) {
        ctx.lineTo(this.sx(lane.shape[i][0]), this.sy(lane.shape[i][1]));
      }
      ctx.strokeStyle = lane.incoming ? "#263445" : "#1a2431";
      ctx.lineWidth = Math.max(lane.width * scale, 2);
      ctx.stroke();
    }
    for (const lane of this.lanes) {
      if (lane.shape.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(this.sx(lane.shape[0][0]), this.sy(lane.shape[0][1]));
      for (let i = 1; i < lane.shape.length; i++) {
        ctx.lineTo(this.sx(lane.shape[i][0]), this.sy(lane.shape[i][1]));
      }
      ctx.strokeStyle = "rgba(139,152,165,0.20)";
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Junction box.
    const jx = this.sx(-12);
    const jy = this.sy(12);
    const js = 24 * scale;
    ctx.fillStyle = "rgba(34,211,238,0.035)";
    ctx.fillRect(jx, jy, js, js);
    ctx.strokeStyle = "rgba(34,211,238,0.28)";
    ctx.lineWidth = 1;
    ctx.strokeRect(jx, jy, js, js);

    // Approach compass labels.
    ctx.fillStyle = "rgba(139,152,165,0.55)";
    ctx.font = "600 11px 'Inter', 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const edge = this.focus * 0.92;
    ctx.fillText("N", this.sx(0), this.sy(edge));
    ctx.fillText("S", this.sx(0), this.sy(-edge));
    ctx.fillText("E", this.sx(edge), this.sy(0));
    ctx.fillText("W", this.sx(-edge), this.sy(0));

    // Vehicles: 7 px rounded squares coloured by approach.
    for (const vehicle of vehicles) {
      const x = this.sx(vehicle.x);
      const y = this.sy(vehicle.y);
      const size = 7;
      ctx.globalAlpha = vehicle.alpha;
      ctx.fillStyle = APPROACH_COLORS[approachOf(vehicle.edge)] ?? "#8B98A5";
      ctx.strokeStyle = "rgba(10,14,20,0.8)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x - size / 2, y - size / 2, size, size, 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}

/** Interpolate vehicle positions between the previous and latest frame. */
export function interpolateVehicles(
  prev: Frame | null,
  next: Frame | null,
  k: number
): DrawVehicle[] {
  if (!next) return [];
  const clamped = Math.min(Math.max(k, 0), 1);
  if (!prev || clamped >= 1) {
    return next.vehicles.map((v) => ({ x: v.x, y: v.y, edge: v.edge, alpha: 1 }));
  }
  const prevById = new Map(prev.vehicles.map((v) => [v.id, v]));
  const out: DrawVehicle[] = [];
  for (const v of next.vehicles) {
    const before = prevById.get(v.id);
    if (!before) {
      // Newly departed vehicle: fade in at its current position.
      out.push({ x: v.x, y: v.y, edge: v.edge, alpha: Math.min(clamped * 3, 1) });
      continue;
    }
    out.push({
      x: before.x + (v.x - before.x) * clamped,
      y: before.y + (v.y - before.y) * clamped,
      edge: v.edge,
      alpha: 1,
    });
  }
  return out;
}