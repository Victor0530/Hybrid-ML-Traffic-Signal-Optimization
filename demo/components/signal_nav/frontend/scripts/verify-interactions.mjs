/**
 * Interaction QA for the built signal_nav component (dist/ served over HTTP).
 *
 *   node scripts/verify-interactions.mjs [baseUrl]
 *
 * Uses the locally installed Chrome via puppeteer-core (no browser download).
 * Runs the component in its standalone preview mode, where a selection updates
 * the active state locally — so aria-pressed mirrors what Streamlit would
 * receive through setComponentValue.
 */
import puppeteer from "puppeteer-core";

const BASE = process.argv[2] ?? "http://127.0.0.1:8123/index.html";
const CHROME =
  process.env.CHROME_PATH ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";

let failures = 0;
function check(name, ok, extra = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? ` — ${extra}` : ""}`);
  if (!ok) failures++;
}

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: [
    "--enable-unsafe-swiftshader",
    "--use-angle=swiftshader",
    "--no-first-run",
    "--hide-scrollbars",
  ],
  defaultViewport: { width: 460, height: 420 },
});

const page = await browser.newPage();
page.on("pageerror", (err) => check("no page errors", false, String(err)));

const pressed = () =>
  page.evaluate(() => document.querySelector('.view-label[aria-pressed="true"]')?.dataset.view ?? null);

// lens centre ≈ label left edge minus (screen radius + gap)
const pointFor = (view) =>
  page.evaluate((v) => {
    const el = document.querySelector(`.view-label[data-view="${v}"]`);
    const r = el.getBoundingClientRect();
    return { x: r.x - 35, y: r.y + r.height / 2 };
  }, view);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

await page.goto(`${BASE}?active=overview`, { waitUntil: "networkidle0" });
await page.waitForSelector("#scene-host canvas");
await sleep(600);

check("one canvas", (await page.$$("#scene-host canvas")).length === 1);
check("initial active overview", (await pressed()) === "overview");

for (const view of ["live", "forecast", "results"]) {
  const p = await pointFor(view);
  await page.mouse.click(p.x, p.y);
  await sleep(450);
  check(`click ${view} lens selects ${view}`, (await pressed()) === view, `got ${await pressed()}`);
}

// pole / plaque → overview
const home = await pointFor("overview");
await page.mouse.click(home.x, home.y);
await sleep(450);
check("click plaque selects overview", (await pressed()) === "overview");

await page.keyboard.press("3");
await sleep(450);
const pole = { x: home.x, y: home.y - 70 };
await page.mouse.click(pole.x, pole.y);
await sleep(450);
check("click pole selects overview", (await pressed()) === "overview");

// keyboard
for (const [key, view] of [["2", "forecast"], ["0", "overview"], ["1", "live"], ["3", "results"]]) {
  await page.keyboard.press(key);
  await sleep(450);
  check(`key ${key} selects ${view}`, (await pressed()) === view);
}

// hover: tooltip + pointer cursor
const lp = await pointFor("live");
await page.mouse.move(lp.x, lp.y);
await sleep(250);
const hoverState = await page.evaluate(() => ({
  tooltip: document.getElementById("tooltip").classList.contains("show"),
  cursor: document.querySelector("#scene-host canvas").style.cursor,
  name: document.querySelector("#tooltip .t-name").textContent,
}));
check("hover shows tooltip", hoverState.tooltip && hoverState.name === "Live run", JSON.stringify(hoverState));
check("hover sets pointer cursor", hoverState.cursor === "pointer");
await page.mouse.move(6, 6);
await sleep(250);
check("tooltip hides on leave", await page.evaluate(() => !document.getElementById("tooltip").classList.contains("show")));

// label buttons are real click targets
await page.click('.view-label[data-view="forecast"]');
await sleep(450);
check("label button selects forecast", (await pressed()) === "forecast");

// narrow frame: labels collapse to screen-reader-only, keyboard still works
await page.setViewport({ width: 240, height: 420 });
await sleep(500);
const narrow = await page.evaluate(() =>
  [...document.querySelectorAll(".view-label")].every((el) => el.offsetWidth <= 1)
);
check("narrow frame hides labels visually", narrow);
await page.keyboard.press("1");
await sleep(450);
check("keyboard works on narrow frame", (await pressed()) === "live");

// compact frame
await page.setViewport({ width: 460, height: 220 });
await page.goto(`${BASE}?active=forecast&compact=1`, { waitUntil: "networkidle0" });
await sleep(600);
const compactState = await page.evaluate(() => ({
  compact: document.body.classList.contains("compact"),
  hintHidden: getComputedStyle(document.getElementById("hint")).display === "none",
  canvasH: document.querySelector("#scene-host canvas").clientHeight,
}));
check("compact mode applied", compactState.compact && compactState.hintHidden, JSON.stringify(compactState));
check("compact canvas fills 220px frame", Math.abs(compactState.canvasH - 220) <= 2, String(compactState.canvasH));
check("compact active forecast", (await pressed()) === "forecast");

// reduced motion: selection still immediate, no page errors
await page.emulateMediaFeatures([{ name: "prefers-reduced-motion", value: "reduce" }]);
await page.setViewport({ width: 460, height: 420 });
await page.goto(`${BASE}?active=overview`, { waitUntil: "networkidle0" });
await sleep(500);
const gp = await pointFor("live");
await page.mouse.click(gp.x, gp.y);
await sleep(150);
check("reduced motion: click selects immediately", (await pressed()) === "live");

await browser.close();
console.log(failures === 0 ? "ALL CHECKS PASSED" : `${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
