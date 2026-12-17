import { existsSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";
import { openFromLanding, showLayers, watchPage } from "./helpers";

const FILE = resolve(
  import.meta.dirname,
  "../../../captures/gemma-3-1b-natlas/long-context.natlas",
);

test.skip(process.env.NA_PERF !== "1", "set NA_PERF=1 to run the perf smoke");
test.skip(!existsSync(FILE), `missing ${FILE} (captures/ is git-ignored)`);

test("long-context: first tile, step latency, worker cache peak", async ({
  page,
}) => {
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
