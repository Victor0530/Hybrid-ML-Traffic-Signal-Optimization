/**
 * signal_nav — dark-studio traffic-signal diorama.
 *
 * Procedural low-poly Three.js scene: hex plinth with painted road markings,
 * pole with a HOME plaque, signal head with three visored lenses. No external
 * assets — every texture is generated on a 2D canvas at startup.
 *
 * The scene owns rendering, picking, hover state and the projected HTML lens
 * labels. main.ts owns the Streamlit protocol and selection timing.
 */
import * as THREE from "three";

export type ViewKey =
  | "overview"
  | "live"
  | "forecast"
  | "results"
  | "method"
  | "data";

export const VIEW_KEYS: ViewKey[] = [
  "overview",
  "live",
  "forecast",
  "results",
  "method",
  "data",
];

export interface SceneCallbacks {
  /** A lens / the pole was clicked in 3D. */
  onPick: (view: ViewKey) => void;
  /** Hover changed; coords are iframe-local (for the tooltip). */
  onHover: (view: ViewKey | null, x: number, y: number, pointerType: string) => void;
}

export interface SignalScene {
  setActive(view: ViewKey): void;
  setCompact(compact: boolean): void;
  setHover(view: ViewKey | null): void;
  setReducedMotion(reduced: boolean): void;
  /** Short click flash; main.ts sends the component value after the pulse. */
  pulse(view: ViewKey): void;
  resize(): void;
  dispose(): void;
}

interface SceneOptions extends SceneCallbacks {
  host: HTMLElement;
  labels: Record<ViewKey, HTMLElement>;
}

/* DESIGN.md §9 tokens */
const C = {
  surface: 0x121923,
  border: 0x1e2a38,
  text: 0xe6edf3,
  green: 0x2bd576,
  amber: 0xf5a623,
  red: 0xff4d4f,
  accent: 0x22d3ee,
};

const FOV = 32;
const HALF_TAN = Math.tan(THREE.MathUtils.degToRad(FOV / 2));
const PULSE_DUR = 0.42;
const RING_DUR = 0.45;
const PLAQUE_PULSE_DUR = 0.4;

/* Lens order follows the real-world convention: red on top, green at the
   bottom. Phases make the overview idle pulse travel green → amber → red. */
const LENS_DEFS: { view: ViewKey; color: number; y: number; phase: number }[] = [
  { view: "results", color: C.red, y: 0.54, phase: (4 * Math.PI) / 3 },
  { view: "forecast", color: C.amber, y: 0.0, phase: (2 * Math.PI) / 3 },
  { view: "live", color: C.green, y: -0.54, phase: 0 },
];

interface LensRig {
  view: ViewKey;
  group: THREE.Group;
  bodyMat: THREE.MeshStandardMaterial;
  coreMat: THREE.MeshBasicMaterial;
  glowMat: THREE.SpriteMaterial;
  ring: THREE.Mesh;
  ringMat: THREE.MeshBasicMaterial;
  emissive: number;
  core: number;
  glow: number;
  scale: number;
  pulseT: number;
  ringT: number;
  phase: number;
}

interface PlaqueRig {
  view: ViewKey;
  group: THREE.Group;
  mat: THREE.MeshStandardMaterial;
  pulseT: number;
}

interface CamRig {
  tx: number;
  ty: number;
  dist: number;
  azim: number;
  elev: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ---- Procedural textures ------------------------------------------------ */

function makeGlowTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(255,255,255,0.85)");
  g.addColorStop(0.22, "rgba(255,255,255,0.38)");
  g.addColorStop(0.5, "rgba(255,255,255,0.10)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Radial falloff for the lens core: hot centre, saturated rim — reads as a
    lamp rather than a painted disc. Multiplied by the lens colour. */
function makeLensTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.45, "rgba(255,255,255,0.82)");
  g.addColorStop(0.8, "rgba(255,255,255,0.5)");
  g.addColorStop(1, "rgba(255,255,255,0.28)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeShadowTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(0,0,0,0.55)");
  g.addColorStop(0.45, "rgba(0,0,0,0.26)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Asphalt, dashed centre line, stop line and a zebra crossing, faded at the
    rim so the painted road melts into the plinth. Deterministic speckle. */
function makeRoadTexture(): THREE.CanvasTexture {
  const S = 512;
  const c = document.createElement("canvas");
  c.width = c.height = S;
  const ctx = c.getContext("2d")!;
  const rand = mulberry32(9001);

  ctx.fillStyle = "#101823";
  ctx.fillRect(0, 0, S, S);
  ctx.fillStyle = "#0b1118";
  ctx.fillRect(0, 288, S, 142);

  for (let i = 0; i < 3200; i++) {
    const x = rand() * S;
    const y = rand() * S;
    const light = rand() > 0.5;
    const a = 0.02 + rand() * 0.05;
    ctx.fillStyle = light ? `rgba(160,175,190,${a})` : `rgba(0,0,0,${a + 0.03})`;
    ctx.fillRect(x, y, 1 + rand(), 1 + rand());
  }

  // road edges
  ctx.fillStyle = "rgba(139,152,165,0.22)";
  ctx.fillRect(0, 291, S, 2);
  ctx.fillRect(0, 426, S, 2);

  // dashed centre line (interrupted at the crossing)
  ctx.fillStyle = "rgba(230,237,243,0.32)";
  for (let x = 16; x < S - 20; x += 52) {
    if (x > 268 && x < 424) continue;
    ctx.fillRect(x, 357, 30, 4);
  }

  // stop line
  ctx.fillStyle = "rgba(230,237,243,0.34)";
  ctx.fillRect(286, 296, 7, 60);

  // zebra crossing
  ctx.fillStyle = "rgba(230,237,243,0.26)";
  for (let i = 0; i < 7; i++) {
    ctx.fillRect(316, 302 + i * 18, 76, 9);
  }

  // fade everything near the rim
  ctx.globalCompositeOperation = "destination-in";
  const fade = ctx.createRadialGradient(S / 2, S / 2, S * 0.32, S / 2, S / 2, S * 0.5);
  fade.addColorStop(0, "rgba(0,0,0,1)");
  fade.addColorStop(0.75, "rgba(0,0,0,0.85)");
  fade.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, S, S);
  ctx.globalCompositeOperation = "source-over";

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/** Draw letterspaced text manually; canvas letterSpacing is not universal. */
function drawSpacedText(
  ctx: CanvasRenderingContext2D,
  text: string,
  centerX: number,
  y: number,
  gap: number
): void {
  const widths = [...text].map((ch) => ctx.measureText(ch).width);
  const total = widths.reduce((a, b) => a + b, 0) + gap * (text.length - 1);
  let x = centerX - total / 2;
  [...text].forEach((ch, i) => {
    ctx.fillText(ch, x, y);
    x += widths[i] + gap;
  });
}

/** Pole plaque. HOME is one line; Method/Data use a title plus subtitle so
    the full reference name fits the same sign size. */
function makePlaqueTexture(title: string, subtitle?: string): THREE.CanvasTexture {
  const W = 384;
  const H = 112;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#111925";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "#2a3a4d";
  ctx.lineWidth = 3;
  ctx.strokeRect(4, 4, W - 8, H - 8);
  ctx.fillStyle = "#22d3ee";
  ctx.fillRect((W - 44) / 2, 18, 44, 3);

  ctx.textBaseline = "middle";
  if (subtitle) {
    ctx.font = "700 30px 'Space Grotesk', 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = "#e6edf3";
    drawSpacedText(ctx, title, W / 2, 52, 6);
    ctx.font = "600 17px 'Space Grotesk', 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = "#9fb0c0";
    drawSpacedText(ctx, subtitle, W / 2, 82, 3);
  } else {
    ctx.font = "700 38px 'Space Grotesk', 'Segoe UI', system-ui, sans-serif";
    ctx.fillStyle = "#e6edf3";
    drawSpacedText(ctx, title, W / 2, 64, 7);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

/* ---- Camera framing ------------------------------------------------------ */

function rigFor(compact: boolean, aspect: number): CamRig {
  const safeAspect = Math.max(aspect, 0.35);
  if (compact) {
    // head + pole; plinth falls out of frame (legacy compact mode)
    const dist = Math.max(3.45 / (2 * HALF_TAN), 3.1 / (2 * HALF_TAN * safeAspect));
    return { tx: 0.42, ty: 1.92, dist, azim: 0.36, elev: 0.24 };
  }
  // Full diorama at the persistent 580 px frame. The extra margin keeps the
  // near edge of the plinth inside the frame; the taller frame still makes the
  // signal much larger than the old 400 px overview.
  const fullDist = Math.max(5.0 / (2 * HALF_TAN), 5.2 / (2 * HALF_TAN * safeAspect));
  const full = { tx: 0.32, ty: 1.55, dist: fullDist, azim: 0.4, elev: 0.26 };
  if (safeAspect >= 0.95) return full;
  // Narrow (mobile) frames: fitting the full plinth width would shrink the
  // head to a stamp. Blend toward a head+pole framing instead; the plinth
  // edges may bleed out of frame, but the signal itself never crops.
  const k = Math.min(Math.max((0.95 - safeAspect) / 0.6, 0), 1);
  const narrowDist = Math.max(3.3 / (2 * HALF_TAN), 2.4 / (2 * HALF_TAN * safeAspect));
  return {
    tx: full.tx + (0.42 - full.tx) * k,
    ty: full.ty + (1.95 - full.ty) * k,
    dist: full.dist + (narrowDist - full.dist) * k,
    azim: full.azim + (0.36 - full.azim) * k,
    elev: full.elev + (0.24 - full.elev) * k,
  };
}

/* ---- Scene --------------------------------------------------------------- */

export function createSignalScene(opts: SceneOptions): SignalScene | null {
  const { host, labels, onPick, onHover } = opts;

  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, stencil: false });
  } catch {
    return null;
  }
  if (!renderer.getContext()) return null;

  renderer.setClearColor(0x000000, 0);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.domElement.style.cursor = "default";
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 40);

  /* Lighting: cool key, cyan rim, faint warm fill — studio, not daylight. */
  scene.add(new THREE.HemisphereLight(0x35455e, 0x0a0e14, 0.55));
  const key = new THREE.DirectionalLight(0xdce8ff, 1.7);
  key.position.set(2.8, 4.5, 3.2);
  scene.add(key);
  const rim = new THREE.DirectionalLight(C.accent, 0.9);
  rim.position.set(-3.5, 2.2, -2.8);
  scene.add(rim);
  const fill = new THREE.DirectionalLight(C.amber, 0.12);
  fill.position.set(-2, 0.4, 2);
  scene.add(fill);

  const glowTex = makeGlowTexture();
  const lensTex = makeLensTexture();
  const shadowTex = makeShadowTexture();
  const roadTex = makeRoadTexture();
  const plaqueTexHome = makePlaqueTexture("HOME");
  const plaqueTexMethod = makePlaqueTexture("METHOD", "& NOTATION");
  const plaqueTexData = makePlaqueTexture("DATA", "& ARTIFACTS");
  const textures = [
    glowTex,
    lensTex,
    shadowTex,
    roadTex,
    plaqueTexHome,
    plaqueTexMethod,
    plaqueTexData,
  ];

  const root = new THREE.Group();
  scene.add(root);

  /* ---- Plinth / diorama base ---- */
  const homeGroup = new THREE.Group();
  homeGroup.userData.view = "overview";
  root.add(homeGroup);

  const plinthGeo = new THREE.CylinderGeometry(1.95, 2.05, 0.16, 6);
  const plinth = new THREE.Mesh(
    plinthGeo,
    new THREE.MeshStandardMaterial({ color: C.surface, roughness: 0.9, metalness: 0.05, flatShading: true })
  );
  plinth.rotation.y = Math.PI / 6; // flat face toward the camera
  homeGroup.add(plinth);

  const plinthEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(plinthGeo),
    new THREE.LineBasicMaterial({ color: 0x263343, transparent: true, opacity: 0.6 })
  );
  plinthEdges.rotation.y = plinth.rotation.y;
  plinthEdges.raycast = () => {};
  homeGroup.add(plinthEdges);

  const road = new THREE.Mesh(
    new THREE.CircleGeometry(1.94, 6),
    new THREE.MeshStandardMaterial({ map: roadTex, transparent: true, roughness: 0.95, metalness: 0, depthWrite: false })
  );
  road.rotation.x = -Math.PI / 2;
  road.rotation.z = Math.PI / 6;
  road.position.y = 0.082;
  road.renderOrder = 1;
  homeGroup.add(road);

  const contactShadow = new THREE.Mesh(
    new THREE.PlaneGeometry(1.7, 1.7),
    new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, opacity: 0.55, depthWrite: false })
  );
  contactShadow.rotation.x = -Math.PI / 2;
  contactShadow.scale.y = 0.55;
  contactShadow.position.set(-0.16, 0.088, 0.12);
  contactShadow.renderOrder = 2;
  contactShadow.raycast = () => {};
  homeGroup.add(contactShadow);

  // soft accent pool seating the diorama in space
  const underglow = new THREE.Mesh(
    new THREE.PlaneGeometry(5.6, 5.6),
    new THREE.MeshBasicMaterial({
      map: glowTex, color: C.accent, transparent: true, opacity: 0.16,
      blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false,
    })
  );
  underglow.rotation.x = -Math.PI / 2;
  underglow.position.y = -0.085;
  underglow.raycast = () => {};
  root.add(underglow);

  /* ---- Pole + plaque ---- */
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x2a3849, roughness: 0.35, metalness: 0.7 });
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.068, 2.12, 8), poleMat);
  pole.position.y = 1.14;
  homeGroup.add(pole);

  const collar = new THREE.Mesh(
    new THREE.CylinderGeometry(0.1, 0.125, 0.14, 8),
    new THREE.MeshStandardMaterial({ color: 0x1a2430, roughness: 0.5, metalness: 0.5, flatShading: true })
  );
  collar.position.y = 0.15;
  homeGroup.add(collar);

  const plaqueDefs: { view: ViewKey; y: number; texture: THREE.Texture }[] = [
    { view: "overview", y: 0.66, texture: plaqueTexHome },
    { view: "method", y: 0.92, texture: plaqueTexMethod },
    { view: "data", y: 1.18, texture: plaqueTexData },
  ];
  const plaques: PlaqueRig[] = [];
  for (const def of plaqueDefs) {
    const group = new THREE.Group();
    group.position.set(0, def.y, 0);
    group.userData.view = def.view;
    const mat = new THREE.MeshStandardMaterial({
      map: def.texture,
      emissive: 0xffffff,
      emissiveMap: def.texture,
      emissiveIntensity: 0.32,
      roughness: 0.6,
      metalness: 0.1,
    });
    const plaque = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.18, 0.04), mat);
    plaque.position.z = 0.07;
    group.add(plaque);
    homeGroup.add(group);
    plaques.push({ view: def.view, group, mat, pulseT: 0 });
  }

  /* ---- Signal head ---- */
  const head = new THREE.Group();
  head.position.y = 2.5;
  homeGroup.add(head);

  const housingMat = new THREE.MeshStandardMaterial({ color: 0x1c2531, roughness: 0.55, metalness: 0.35 });
  const housingGeo = new THREE.BoxGeometry(0.66, 1.78, 0.36);
  const housing = new THREE.Mesh(housingGeo, housingMat);
  head.add(housing);

  const housingEdges = new THREE.LineSegments(
    new THREE.EdgesGeometry(housingGeo),
    new THREE.LineBasicMaterial({ color: 0x2e3d50, transparent: true, opacity: 0.5 })
  );
  housingEdges.raycast = () => {};
  head.add(housingEdges);

  const panel = new THREE.Mesh(
    new THREE.BoxGeometry(0.6, 1.7, 0.03),
    new THREE.MeshStandardMaterial({ color: 0x131c26, roughness: 0.8, metalness: 0.2 })
  );
  panel.position.z = 0.185;
  head.add(panel);

  const capMat = new THREE.MeshStandardMaterial({ color: 0x101720, roughness: 0.5, metalness: 0.4 });
  const capGeo = new THREE.BoxGeometry(0.7, 0.07, 0.4);
  const topCap = new THREE.Mesh(capGeo, capMat);
  topCap.position.y = 0.925;
  head.add(topCap);
  const bottomCap = new THREE.Mesh(capGeo, capMat);
  bottomCap.position.y = -0.925;
  head.add(bottomCap);

  // tiny cyan status LED — the lab is awake
  const ledMat = new THREE.MeshBasicMaterial({ color: C.accent, transparent: true, opacity: 0.8, toneMapped: false });
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.02, 8, 6), ledMat);
  led.position.set(0.24, 0.84, 0.2);
  led.raycast = () => {};
  head.add(led);

  /* ---- Lenses ---- */
  const lenses: LensRig[] = [];
  const pickRoots: THREE.Object3D[] = [homeGroup];

  for (const def of LENS_DEFS) {
    const group = new THREE.Group();
    group.position.set(0, def.y, 0);
    group.userData.view = def.view;
    head.add(group);
    pickRoots.push(group);

    const rimMesh = new THREE.Mesh(
      new THREE.TorusGeometry(0.205, 0.028, 6, 28),
      new THREE.MeshStandardMaterial({ color: 0x0a0f15, roughness: 0.4, metalness: 0.5 })
    );
    rimMesh.position.z = 0.21;
    group.add(rimMesh);

    const bodyMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(def.color).multiplyScalar(0.28),
      emissive: def.color,
      emissiveIntensity: 0.05,
      roughness: 0.25,
      metalness: 0.05,
    });
    const body = new THREE.Mesh(new THREE.CylinderGeometry(0.185, 0.185, 0.05, 24), bodyMat);
    body.rotation.x = Math.PI / 2;
    body.position.z = 0.2;
    group.add(body);

    const coreMat = new THREE.MeshBasicMaterial({
      color: def.color, map: lensTex, transparent: true, opacity: 0.1, toneMapped: false,
    });
    const core = new THREE.Mesh(new THREE.CircleGeometry(0.15, 24), coreMat);
    core.position.z = 0.235;
    group.add(core);

    // visor: half-tube hood over the top of the lens, tilted so its opening
    // faces down-and-forward like a real signal hood. Depth tapers from full
    // at the crown to shallow at the sides so the silhouette stays a hood.
    const visorGeo = new THREE.CylinderGeometry(0.245, 0.245, 0.3, 10, 1, true, Math.PI / 2, Math.PI);
    visorGeo.rotateX(Math.PI / 2);
    const vPos = visorGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < vPos.count; i++) {
      const topness = Math.max(vPos.getY(i), 0) / 0.245; // 1 at crown, 0 at sides
      vPos.setZ(i, vPos.getZ(i) * (0.3 + 0.7 * topness));
    }
    vPos.needsUpdate = true;
    visorGeo.computeVertexNormals();
    const visor = new THREE.Mesh(
      visorGeo,
      new THREE.MeshStandardMaterial({ color: 0x232f3e, roughness: 0.6, metalness: 0.3, side: THREE.DoubleSide, flatShading: true })
    );
    visor.position.set(0, 0.01, 0.28);
    visor.rotation.x = -0.12;
    group.add(visor);

    const visorEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(visorGeo, 20),
      new THREE.LineBasicMaterial({ color: 0x2e3d50, transparent: true, opacity: 0.45 })
    );
    visorEdges.position.copy(visor.position);
    visorEdges.rotation.copy(visor.rotation);
    visorEdges.raycast = () => {};
    group.add(visorEdges);

    const glowMat = new THREE.SpriteMaterial({
      map: glowTex, color: def.color, transparent: true, opacity: 0.02,
      blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false,
    });
    const glow = new THREE.Sprite(glowMat);
    glow.scale.setScalar(1.25);
    glow.position.z = 0.32;
    glow.raycast = () => {}; // glow must not steal clicks from neighbours
    group.add(glow);

    const ringMat = new THREE.MeshBasicMaterial({
      color: def.color, transparent: true, opacity: 0, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false,
    });
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.24, 0.275, 40), ringMat);
    ring.position.z = 0.33;
    ring.visible = false;
    ring.raycast = () => {};
    group.add(ring);

    lenses.push({
      view: def.view, group, bodyMat, coreMat, glowMat, ring, ringMat,
      emissive: 0.05, core: 0.1, glow: 0.02, scale: 1, pulseT: 0, ringT: 0, phase: def.phase,
    });
  }

  /* ---- State ---- */
  let active: ViewKey = "overview";
  let compact = false;
  let reduced = false;
  let hoverView: ViewKey | null = null;
  let disposed = false;

  let width = 1;
  let height = 1;
  const rigCur: CamRig = rigFor(false, 1);
  let rigGoal: CamRig = rigFor(false, 1);
  const parallax = { x: 0, y: 0 };
  const parallaxGoal = { x: 0, y: 0 };
  const pointerNDC = new THREE.Vector2();
  const raycaster = new THREE.Raycaster();
  const tmpV = new THREE.Vector3();
  const tmpEdge = new THREE.Vector3();
  const camRight = new THREE.Vector3();

  const labelSize: Record<ViewKey, { w: number; h: number }> = {
    overview: { w: 60, h: 20 },
    live: { w: 70, h: 20 },
    forecast: { w: 80, h: 20 },
    results: { w: 70, h: 20 },
    method: { w: 130, h: 20 },
    data: { w: 120, h: 20 },
  };
  const labelHidden: Record<ViewKey, boolean> = {
    overview: false,
    live: false,
    forecast: false,
    results: false,
    method: false,
    data: false,
  };

  function measureLabels(): void {
    for (const v of VIEW_KEYS) {
      const el = labels[v];
      if (!labelHidden[v] && !document.body.classList.contains("no-scene")) {
        labelSize[v] = { w: el.offsetWidth, h: el.offsetHeight };
      }
    }
  }

  function resize(): void {
    if (disposed) return;
    width = Math.max(host.clientWidth, 1);
    height = Math.max(host.clientHeight, 1);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    rigGoal = rigFor(compact, camera.aspect);
    measureLabels();
  }

  const ro = new ResizeObserver(() => resize());
  ro.observe(host);
  resize();
  // snap the camera on first layout (no animated fly-in on load)
  Object.assign(rigCur, rigGoal);

  /* ---- Picking ---- */
  function viewAt(clientX: number, clientY: number): ViewKey | null {
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNDC.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointerNDC, camera);
    const hits = raycaster.intersectObjects(pickRoots, true);
    for (const hit of hits) {
      let obj: THREE.Object3D | null = hit.object;
      while (obj) {
        if (obj.userData.view) return obj.userData.view as ViewKey;
        obj = obj.parent;
      }
    }
    return null;
  }

  function applyHover(view: ViewKey | null, x: number, y: number, pointerType: string): void {
    if (view !== hoverView) {
      hoverView = view;
      renderer.domElement.style.cursor = view ? "pointer" : "default";
    }
    onHover(view, x, y, pointerType);
  }

  const canvas = renderer.domElement;

  function onPointerMove(e: PointerEvent): void {
    const rect = canvas.getBoundingClientRect();
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    if (!reduced) {
      parallaxGoal.x = nx * 0.055;
      parallaxGoal.y = -ny * 0.035;
    }
    if (e.pointerType === "touch") return; // no hover tooltips on touch
    const rectX = e.clientX - rect.left;
    const rectY = e.clientY - rect.top;
    applyHover(viewAt(e.clientX, e.clientY), rectX, rectY, e.pointerType);
  }

  function onPointerLeave(): void {
    parallaxGoal.x = 0;
    parallaxGoal.y = 0;
    applyHover(null, 0, 0, "mouse");
  }

  function onClick(e: MouseEvent): void {
    const view = viewAt(e.clientX, e.clientY);
    if (view) onPick(view);
  }

  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerleave", onPointerLeave);
  canvas.addEventListener("click", onClick);

  /* ---- Animation ---- */
  let lastPaint = performance.now();
  let elapsed = 0;
  let raf = 0;
  let running = false;
  let inView = true;

  function lensTargets(lens: LensRig, t: number): { e: number; c: number; g: number } {
    if (active === "overview") {
      if (reduced) return { e: 0.5, c: 0.45, g: 0.18 };
      const s = 0.5 + 0.5 * Math.sin((t * 2 * Math.PI) / 3.8 - lens.phase);
      return { e: 0.18 + 0.55 * s, c: 0.22 + 0.42 * s, g: 0.07 + 0.26 * s };
    }
    if (lens.view === active) {
      const breath = reduced ? 0 : 0.06 * Math.sin(t * 1.7);
      return { e: 1.45 + breath, c: 0.9, g: 0.85 + breath * 0.5 };
    }
    return { e: 0.055, c: 0.1, g: 0.02 };
  }

  function update(dt: number, t: number): void {
    const k = 1 - Math.exp(-dt * 9);
    const kCam = reduced ? 1 : 1 - Math.exp(-dt * 5);
    const kPar = reduced ? 1 : 1 - Math.exp(-dt * 4);

    // camera rig + parallax + idle drift
    rigCur.tx += (rigGoal.tx - rigCur.tx) * kCam;
    rigCur.ty += (rigGoal.ty - rigCur.ty) * kCam;
    rigCur.dist += (rigGoal.dist - rigCur.dist) * kCam;
    rigCur.azim += (rigGoal.azim - rigCur.azim) * kCam;
    rigCur.elev += (rigGoal.elev - rigCur.elev) * kCam;
    parallax.x += (parallaxGoal.x - parallax.x) * kPar;
    parallax.y += (parallaxGoal.y - parallax.y) * kPar;
    const drift = reduced ? 0 : Math.sin(t * 0.21) * 0.018;
    const driftY = reduced ? 0 : Math.sin(t * 0.17 + 1.3) * 0.01;
    const az = rigCur.azim + parallax.x + drift;
    const el = Math.max(rigCur.elev + parallax.y + driftY, -0.05);
    camera.position.set(
      rigCur.tx + rigCur.dist * Math.sin(az) * Math.cos(el),
      rigCur.ty + rigCur.dist * Math.sin(el),
      rigCur.dist * Math.cos(az) * Math.cos(el)
    );
    camera.lookAt(rigCur.tx, rigCur.ty, 0);
    camera.updateMatrixWorld();

    // lenses
    for (const lens of lenses) {
      const target = lensTargets(lens, t);
      let eGoal = target.e;
      let gGoal = target.g;
      const cGoal = target.c;
      let scaleGoal = 1;
      const hovered = hoverView === lens.view;
      if (hovered) {
        eGoal += 0.25;
        gGoal += 0.12;
        scaleGoal = reduced ? 1 : 1.055;
      }
      lens.emissive += (eGoal - lens.emissive) * k;
      lens.core += (cGoal - lens.core) * k;
      lens.glow += (gGoal - lens.glow) * k;
      lens.scale += (scaleGoal - lens.scale) * k;

      let flash = 0;
      if (lens.pulseT > 0) {
        lens.pulseT = Math.max(lens.pulseT - dt, 0);
        flash = Math.sin(Math.PI * (1 - lens.pulseT / PULSE_DUR));
      }
      lens.bodyMat.emissiveIntensity = lens.emissive + flash * 1.5;
      lens.coreMat.opacity = Math.min(lens.core + flash * 0.5, 1);
      lens.glowMat.opacity = lens.glow + flash * 0.5;
      lens.group.scale.setScalar(lens.scale + flash * 0.09);

      if (lens.ringT > 0) {
        lens.ringT = Math.max(lens.ringT - dt, 0);
        const p = 1 - lens.ringT / RING_DUR;
        lens.ring.visible = true;
        lens.ring.scale.setScalar(1 + 1.7 * p);
        lens.ringMat.opacity = 0.75 * (1 - p) * (1 - p);
      } else if (lens.ring.visible) {
        lens.ring.visible = false;
        lens.ringMat.opacity = 0;
      }
    }

    // pole plaque hover / active / pulse + status LED
    for (const plaque of plaques) {
      const isHover = hoverView === plaque.view;
      const isActive = active === plaque.view;
      const goal = isHover ? 0.62 : isActive ? 0.48 : 0.3;
      let flash = 0;
      if (plaque.pulseT > 0) {
        plaque.pulseT = Math.max(plaque.pulseT - dt, 0);
        flash = Math.sin(Math.PI * (1 - plaque.pulseT / PLAQUE_PULSE_DUR));
      }
      plaque.mat.emissiveIntensity +=
        (goal + flash * 0.6 - plaque.mat.emissiveIntensity) * k;
      const scale =
        1 + ((isHover || isActive) && !reduced ? 0.03 : 0) + flash * 0.05;
      plaque.group.scale.setScalar(scale);
    }
    ledMat.opacity = reduced ? 0.8 : 0.4 + 0.5 * (0.5 + 0.5 * Math.sin(t * 2.2));

    positionLabels();
  }

  function placeLabel(view: ViewKey, anchor: THREE.Object3D, worldRadius: number): void {
    const el = labels[view];
    anchor.getWorldPosition(tmpV);
    const depth = camera.position.distanceTo(tmpV);
    tmpV.project(camera);
    const behind = tmpV.z > 1;
    const ax = (tmpV.x * 0.5 + 0.5) * width;
    const ay = (-tmpV.y * 0.5 + 0.5) * height;
    const pxPerUnit = height / (2 * HALF_TAN * Math.max(depth, 0.001));
    const rPx = worldRadius * pxPerUnit;

    const tooNarrow = width < 250;
    const offscreen = behind || ay < -labelSize[view].h || ay > height + labelSize[view].h;
    const hide = tooNarrow || offscreen;
    if (hide !== labelHidden[view]) {
      labelHidden[view] = hide;
      el.classList.toggle("label-hidden", hide);
      measureLabels();
    }
    if (hide) return;

    const size = labelSize[view];
    let x = ax + rPx + 12;
    let y = ay - size.h / 2;
    x = Math.min(Math.max(x, 6), Math.max(width - size.w - 6, 6));
    y = Math.min(Math.max(y, 4), Math.max(height - size.h - 4, 4));
    el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
  }

  function positionLabels(): void {
    camRight.setFromMatrixColumn(camera.matrixWorld, 0);
    for (const lens of lenses) {
      // screen radius from a world-space edge point (perspective-correct)
      lens.group.getWorldPosition(tmpEdge);
      tmpEdge.addScaledVector(camRight, 0.245);
      const depthEdge = camera.position.distanceTo(tmpEdge);
      const depthCenter = camera.position.distanceTo(lens.group.getWorldPosition(tmpV));
      const rWorld = 0.245 * (depthCenter / Math.max(depthEdge, 0.001));
      placeLabel(lens.view, lens.group, rWorld);
    }
    for (const plaque of plaques) {
      placeLabel(plaque.view, plaque.group, 0.34);
    }
  }

  function frame(): void {
    raf = requestAnimationFrame(frame);
    const now = performance.now();
    const dt = Math.min((now - lastPaint) / 1000, 0.05);
    lastPaint = now;
    elapsed += dt;
    update(dt, elapsed);
    renderer.render(scene, camera);
  }

  function start(): void {
    if (running || disposed || document.hidden || !inView) return;
    running = true;
    lastPaint = performance.now(); // flush the paused interval
    raf = requestAnimationFrame(frame);
  }

  function stop(): void {
    running = false;
    cancelAnimationFrame(raf);
  }

  function onVisibility(): void {
    if (document.hidden) stop();
    else start();
  }
  document.addEventListener("visibilitychange", onVisibility);

  // Pause the render loop while the signal is scrolled out of view (e.g. the
  // user is watching the live intersection below). Keeps the main thread and
  // GPU free during live runs without tearing down the WebGL context.
  const viewObserver = new IntersectionObserver((entries) => {
    inView = entries.some((entry) => entry.isIntersecting);
    if (inView) start();
    else stop();
  });
  viewObserver.observe(host);

  function onContextLost(e: Event): void {
    e.preventDefault();
    console.warn("[signal_nav] WebGL context lost; showing in-frame fallback");
    stop();
    document.body.classList.add("no-scene");
    const fb = document.getElementById("fallback");
    if (fb) fb.hidden = false;
  }
  function onContextRestored(): void {
    console.info("[signal_nav] WebGL context restored");
    document.body.classList.remove("no-scene");
    const fb = document.getElementById("fallback");
    if (fb) fb.hidden = true;
    resize();
    start();
  }
  canvas.addEventListener("webglcontextlost", onContextLost);
  canvas.addEventListener("webglcontextrestored", onContextRestored);

  start();

  /* ---- Public API ---- */
  return {
    setActive(view: ViewKey): void {
      active = view;
    },
    setCompact(next: boolean): void {
      if (compact === next) return;
      compact = next;
      rigGoal = rigFor(compact, camera.aspect);
      if (reduced) Object.assign(rigCur, rigGoal);
    },
    setHover(view: ViewKey | null): void {
      hoverView = view;
      renderer.domElement.style.cursor = view ? "pointer" : "default";
    },
    setReducedMotion(next: boolean): void {
      reduced = next;
      if (reduced) {
        parallaxGoal.x = 0;
        parallaxGoal.y = 0;
        Object.assign(rigCur, rigGoal);
      }
    },
    pulse(view: ViewKey): void {
      if (reduced) return;
      const plaque = plaques.find((p) => p.view === view);
      if (plaque) {
        plaque.pulseT = PLAQUE_PULSE_DUR;
        return;
      }
      const lens = lenses.find((l) => l.view === view);
      if (lens) {
        lens.pulseT = PULSE_DUR;
        lens.ringT = RING_DUR;
      }
    },
    resize,
    dispose(): void {
      if (disposed) return;
      disposed = true;
      stop();
      ro.disconnect();
      viewObserver.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("click", onClick);
      canvas.removeEventListener("webglcontextlost", onContextLost);
      canvas.removeEventListener("webglcontextrestored", onContextRestored);
      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.geometry) mesh.geometry.dispose();
        const mat = (mesh as unknown as { material?: THREE.Material | THREE.Material[] }).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      textures.forEach((tex) => tex.dispose());
      renderer.dispose();
      canvas.remove();
    },
  };
}
