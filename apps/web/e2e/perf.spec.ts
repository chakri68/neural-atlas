import { existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";
import { openFromLanding, showLayers, watchPage } from "./helpers";

const FILE = resolve(
  import.meta.dirname,
  "../../../captures/gemma-3-1b-natlas/long-context.natlas",
);

test.skip(process.env.NA_PERF !== "1", "set NA_PERF=1 to run the perf smoke");

const BRAIN_FILE = process.env.NA_PERF_NATLAS ?? "";

test("long-context: first tile, step latency, worker cache peak", async ({
  page,
}) => {
  test.skip(!existsSync(FILE), `missing ${FILE} (captures/ is git-ignored)`);
  test.setTimeout(180_000);
  await watchPage(page);
  await page.goto("/?debug=1");
  const t0 = Date.now();
  await openFromLanding(page, FILE);
  await showLayers(page);
  await expect(
    page.getByLabel("Activation atlas", { exact: true }),
  ).toBeVisible({ timeout: 60_000 });
  await expect
    .poll(() => page.evaluate(() => window.__naDebug!.textures()), {
      timeout: 60_000,
    })
    .toBeGreaterThan(0);
  const firstTileMs = Date.now() - t0;

  const steps = 20;
  const lat: number[] = [];
  for (let i = 0; i < steps; i++) {
    const s = Date.now();
    await page.keyboard.press("ArrowRight");
    await page.evaluate(
      () =>
        new Promise((r) =>
          requestAnimationFrame(() => requestAnimationFrame(r)),
        ),
    );
    lat.push(Date.now() - s);
  }
  const mean = lat.reduce((a, b) => a + b, 0) / lat.length;
  const max = Math.max(...lat);
  const heap = await page.evaluate(
    () =>
      (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory
        ?.usedJSHeapSize ?? null,
  );
  console.log(
    `[perf] file=${(statSync(FILE).size / 1024 ** 2).toFixed(1)} MiB ` +
      `first_tile_ms=${firstTileMs} step_mean_ms=${mean.toFixed(1)} step_max_ms=${max} ` +
      `main_heap_MiB=${heap === null ? "n/a" : (heap / 1024 ** 2).toFixed(1)} ` +
      `worker_cache_peak=not exposed (LRU budget 256 MiB, enforced by cache.test.ts)`,
  );
  expect(firstTileMs).toBeLessThan(3000);
});

test("brain: layout time, orbit frame time, step-to-coloured", async ({
  page,
}) => {
  test.skip(
    !BRAIN_FILE || !existsSync(BRAIN_FILE),
    "set NA_PERF_NATLAS to the path of a Gemma .natlas recording",
  );
  test.setTimeout(240_000);
  await watchPage(page);
  await page.goto("/?debug=1");
  await openFromLanding(page, BRAIN_FILE);
  await expect(page.getByLabel("Brain view", { exact: true })).toBeVisible({
    timeout: 60_000,
  });
  const brain = () =>
    page.evaluate(() => {
      const b = window.__naDebug!.brain();
      return b
        ? { laidOut: b.laidOut, layers: b.layers, layoutMs: b.layoutMs }
        : null;
    });
  await expect
    .poll(async () => (await brain())?.layoutMs ?? null, {
      timeout: 120_000,
      intervals: [250],
    })
    .not.toBeNull();
  const layoutMs = (await brain())!.layoutMs!;

  // Orbit by dragging, and time frames with requestAnimationFrame.
  await page.evaluate(() => {
    const w = window as unknown as { __dts: number[]; __stop: boolean };
    w.__dts = [];
    w.__stop = false;
    let prev = performance.now();
    const tick = (t: number) => {
      w.__dts.push(t - prev);
      prev = t;
      if (!w.__stop) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  const box = (await page
    .getByLabel("Brain view", { exact: true })
    .boundingBox())!;
  const cx = box.x + box.width / 2;
  const cy = box.y + box.height / 2;
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  for (let i = 0; i < 90; i++) {
    await page.mouse.move(
      cx + Math.sin(i / 8) * 200,
      cy + Math.cos(i / 11) * 80,
    );
  }
  await page.mouse.up();
  const dts = await page.evaluate(() => {
    const w = window as unknown as { __dts: number[]; __stop: boolean };
    w.__stop = true;
    return w.__dts.slice(2);
  });
  dts.sort((a, b) => a - b);
  // Enough frames were sampled for the median to mean something.
  expect(dts.length).toBeGreaterThanOrEqual(30);
  const medianFrame = dts[Math.floor(dts.length / 2)]!;

  // Step latency to coloured. Each jump goes to a token at least 3 away from the last, so it is
  // neither the prefetched next position nor in the 8-entry colour cache.
  const nTok = await page.locator(".toks .tok").count();
  const stepsMs: number[] = [];
  for (let k = 2; k < nTok - 1 && stepsMs.length < 8; k += 3) {
    await page.locator(".toks .tok").nth(k).click();
    await expect
      .poll(() =>
        page.evaluate(() => window.__naDebug!.brain()!.colouredPosition),
      )
      .toBe(k);
    const ms = await page.evaluate(() => window.__naDebug!.brain()!.stepMs);
    if (ms !== null && ms > 0) stepsMs.push(ms);
  }
  expect(stepsMs.length, "uncached step samples").toBeGreaterThanOrEqual(5);
  const stepMean = stepsMs.reduce((a, b) => a + b, 0) / (stepsMs.length || 1);
  const stepMax = Math.max(0, ...stepsMs);
  const cpuFrame = await page.evaluate(
    () => window.__naDebug!.brain()!.frameMs,
  );
  const points = await page.evaluate(() => window.__naDebug!.brain()!.points);
  console.log(
    `[perf:brain] file=${(statSync(BRAIN_FILE).size / 1024 ** 2).toFixed(1)} MiB points=${points} ` +
      `layout_ms=${layoutMs.toFixed(0)} orbit_frames=${dts.length} orbit_median_raf_ms=${medianFrame.toFixed(1)} median_cpu_frame_ms=${cpuFrame} ` +
      `step_to_coloured_mean_ms=${stepMean.toFixed(1)} step_max_ms=${stepMax.toFixed(1)}`,
  );
  expect(layoutMs).toBeLessThan(5000);
  // The rAF median is quantised to vsync (16.67 ms at 60 Hz), so it only catches gross stalls.
  // The CPU frameMs median is the real signal.
  // rAF is vsync-quantised at 16.67 ms on a 60 Hz display, so allow a hair.
  expect(medianFrame).toBeLessThan(17.5);
  expect(cpuFrame ?? 0).toBeLessThan(16.7);
  expect(stepMean).toBeLessThan(250);
});

test("brain: Layers is usable while the layout is still running", async ({
  page,
}) => {
  test.skip(
    !BRAIN_FILE || !existsSync(BRAIN_FILE),
    "set NA_PERF_NATLAS to the path of a Gemma .natlas recording",
  );
  test.setTimeout(120_000);
  await watchPage(page);
  await page.goto("/?debug=1");
  await openFromLanding(page, BRAIN_FILE);
  await expect(page.getByLabel("Brain view", { exact: true })).toBeVisible({
    timeout: 60_000,
  });
  // Read progress and press 2 in the same page task, so the reading is the real state.
  const mid = await page.evaluate(() => {
    const b = window.__naDebug!.brain()!;
    const r = { laidOut: b.laidOut, layers: b.layers };
    document.dispatchEvent(
      new KeyboardEvent("keydown", { key: "2", bubbles: true }),
    );
    return r;
  });
  const t0 = Date.now();
  await expect(
    page.getByRole("button", { name: "Layers", exact: true }),
  ).toHaveAttribute("aria-pressed", "true", { timeout: 500 });
  await expect(
    page.getByLabel("Activation atlas", { exact: true }),
  ).toBeVisible({ timeout: 500 });
  console.log(
    `[perf:brain] pressed 2 at laidOut=${mid.laidOut}/${mid.layers}, Layers active after ${Date.now() - t0} ms`,
  );
  expect(mid.laidOut, "layout was still in progress").toBeLessThan(mid.layers);
});
