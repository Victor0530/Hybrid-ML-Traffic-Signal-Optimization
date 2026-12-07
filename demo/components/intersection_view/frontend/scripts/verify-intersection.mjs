/**
 * Standalone QA for the built intersection_view component (dist/ over HTTP).
 *
 *   node scripts/verify-intersection.mjs [baseUrl]
 *
 * Uses the locally installed Chrome via puppeteer-core (no browser download).
 * The component exposes window.__intersection for this check only; Streamlit
 * never calls it.
 */
import puppeteer from "puppeteer-core";

const BASE = process.argv[2] ?? "http://127.0.0.1:8124/index.html";
const CHROME =
  process.env.CHROME_PATH ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";

let failures = 0;
function check(name, ok, extra = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? ` — ${extra}` : ""}`);
  if (!ok) failures++;
}

const LANES = [
  {
    edge: "north_in",
    approach: "north",
    incoming: true,
    shape: [
      [-1.6, 70],
      [-1.6, 12],
    ],
    width: 3.2,
  },
  {
    edge: "east_out",
    approach: "east",
    incoming: false,
    shape: [
      [12, 1.6],
      [70, 1.6],
    ],
    width: 3.2,
  },
];
const FRAME = {
  t: 100,
  phase: 4,
  queues: [1, 0, 2, 3],
  waiting: [10, 0, 20, 30],
  arrived_total: 50,
  vehicles: [
    { id: "v1", x: 0, y: 35, edge: "north_in" },
    { id: "v2", x: 30, y: 1.6, edge: "east_out" },
    { id: "v3", x: -30, y: 1.6, edge: "east_in" },
  ],
};

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: [
    "--no-first-run",
    "--hide-scrollbars",
    "--disable-gpu",
  ],
  defaultViewport: { width: 900, height: 620 },
});
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (err) => errors.push(String(err)));
page.on("response", (response) => {
  if (response.status() >= 400 && !response.url().endsWith("/favicon.ico")) {
    errors.push(`${response.status()} ${response.url()}`);
  }
});
page.on("console", (msg) => {
  if (msg.type() === "error" && !msg.text().includes("Failed to load resource")) {
    errors.push(msg.text());
  }
});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

await page.goto(`${BASE}?height=620`, { waitUntil: "networkidle0" });
await page.waitForSelector("#scene-host, #scene");
await sleep(500);

const initial = await page.evaluate(() => window.__intersection?.getState());
check("QA hook is present", Boolean(initial));

await page.evaluate(
  (lanes, frame) =>
    window.__intersection.setArgs({
      lanes,
      lanes_key: "qa",
      mode: "live",
      frame,
      job_id: "qa-job",
      badge: "live",
      caption: "Hybrid · medium · seed 9001 · 300 s",
      duration: 300,
      height: 620,
      focus: 70,
    }),
  LANES,
  FRAME
);
await sleep(250);
const live = await page.evaluate(() => window.__intersection.getState());
check("frame vehicle count", live.vehicleCount === 3, JSON.stringify(live));
check("queue rendered", live.queue === "6 veh", live.queue);
check("waiting rendered", live.waiting === "60 s", live.waiting);
check("throughput rendered", live.throughput === "1800 veh/h", live.throughput);
check("clock rendered", live.clock === "100 s", live.clock);
check("phase rendered", live.phase.includes("EW through"), live.phase);
check("live badge", live.badge === "LIVE");
check("progress text", live.progress.includes("SUMO t=100s / 300s"), live.progress);

const canvas = await page.evaluate(() => {
  const el = document.querySelector("#scene");
  return { width: el.width, height: el.height, css: el.clientHeight };
});
check("canvas has a rendered size", canvas.width > 100 && canvas.height > 100, JSON.stringify(canvas));
check("canvas fills the 620px player", canvas.css > 250, String(canvas.css));

await page.evaluate(
  (lanes, frame) =>
    window.__intersection.setArgs({
      lanes,
      lanes_key: "qa",
      mode: "still",
      frame,
      job_id: "qa-job",
      badge: "replay",
      caption: "Replay",
      duration: 300,
      height: 200,
      focus: 70,
    }),
  LANES,
  FRAME
);
await sleep(150);
const still = await page.evaluate(() => window.__intersection.getState());
check("still mode keeps the final frame", still.vehicleCount === 3);
check("replay badge", still.badge === "REPLAY");
check("complete progress", still.progress === "Episode complete", still.progress);
check("per-second cards hidden when complete", await page.evaluate(() => getComputedStyle(document.getElementById("metrics")).display === "none"));

check("no page or console errors", errors.length === 0, errors.join(" | "));
await browser.close();
console.log(failures === 0 ? "ALL CHECKS PASSED" : `${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);