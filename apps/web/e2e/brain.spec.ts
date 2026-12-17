import { expect, test, type Page } from "@playwright/test";
import {
  expected,
  fixture,
  openFromLanding,
  watchPage,
  type Violations,
} from "./helpers";

const TINY = fixture("tiny-valid.natlas");

const brain = (page: Page) =>
  page.evaluate(() => {
    const b = window.__naDebug!.brain();
    return b ? { ...b, clientOf: undefined } : null;
  });

async function openBrain(page: Page): Promise<Violations> {
  const seen = await watchPage(page);
  await page.goto("/?debug=1");
  await openFromLanding(page, TINY);
  await expect(page.getByLabel("Brain view", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Brain", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect
    .poll(() => brain(page).then((b) => b?.points ?? 0))
    .toBeGreaterThan(0);
  return seen;
}

test("opens in Brain and arranges every layer", async ({ page }) => {
  const seen = await openBrain(page);
  await expect
    .poll(async () => {
      const b = (await brain(page))!;
      return b.laidOut >= b.layers;
    })
    .toBe(true);
  const b = (await brain(page))!;
  expect(b.points).toBeGreaterThan(0);
  expect(b.layers).toBeGreaterThan(0);
  expect(seen.consoleErrors).toEqual([]);
});

test("rapid stepping ends coloured at the final token", async ({ page }) => {
  await openBrain(page);
  const tok = page.getByText(/^Token \d+ \//);
  let last = -1;
  for (let i = 0; i < 60; i++) {
    await page.keyboard.press("ArrowRight");
    const m = /^Token (\d+) \//.exec((await tok.textContent()) ?? "");
    const n = Number(m?.[1]);
    if (n === last) break;
    last = n;
  }
  expect(last).toBeGreaterThan(0);
  await expect
    .poll(async () => (await brain(page))!.colouredPosition)
    .toBe(last);
});

test("hover, select, then 3 shows the same neuron in Neurons", async ({
  page,
}) => {
  await openBrain(page);
  const head = expected.stats_headline.layer0_max;
  await expect
    .poll(async () => (await brain(page))!.laidOut)
    .toBeGreaterThan(0);
  await expect
    .poll(async () => (await brain(page))!.colouredPosition)
    .not.toBeNull();
  const pt = await page.evaluate(
    (h) => window.__naDebug!.brain()!.clientOf(0, h.unit),
    head,
  );
  expect(pt, "point is on screen").not.toBeNull();
  await page.mouse.move(pt!.x - 3, pt!.y);
  await page.mouse.move(pt!.x, pt!.y);
  await expect(page.locator(".hover-card")).toContainText(
    `MLP neuron ${head.unit}`,
  );
  await expect(page.locator(".hover-card")).toContainText("Block 00");
  expect((await brain(page))!.band).toBe(0);
  await page.mouse.down();
  await page.mouse.up();
  await expect(page.locator(".inspector")).toContainText(
    `Block 00 · MLP neuron ${head.unit}`,
  );
  await page.keyboard.press("3");
  await expect(
    page.getByRole("button", { name: "Neurons", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".inspector")).toContainText(
    `Block 00 · MLP neuron ${head.unit}`,
  );
});

test("unrecorded positions are drawn grey, recorded ones are not", async ({
  page,
}) => {
  await openBrain(page);
  const tok = page.getByText(/^Token \d+ \//);
  // The first generated token is recorded in every layer.
  await expect
    .poll(async () => (await brain(page))!.colouredPosition)
    .not.toBeNull();
  expect((await brain(page))!.greyLayers).toEqual([]);
  // The last token has no recorded MLP values: every layer must be grey, not zero-coloured.
  let last = -1;
  for (let i = 0; i < 60; i++) {
    await page.keyboard.press("ArrowRight");
    const n = Number(/^Token (\d+) \//.exec((await tok.textContent())!)![1]);
    if (n === last) break;
    last = n;
  }
  await expect
    .poll(async () => (await brain(page))!.colouredPosition)
    .toBe(last);
  const b = (await brain(page))!;
  expect(b.greyLayers).toEqual(Array.from({ length: b.layers }, (_, i) => i));
  // Stepping back to a recorded token clears the grey.
  await page.keyboard.press("ArrowLeft");
  await expect.poll(async () => (await brain(page))!.greyLayers).toEqual([]);
});

test("the tiny fixture has enough tokens to arrange every block", async ({
  page,
}) => {
  await openBrain(page);
  await expect
    .poll(async () => {
      const b = (await brain(page))!;
      return b.laidOut >= b.layers;
    })
    .toBe(true);
  // Too few tokens would show a status note; this fixture has enough content tokens.
  await expect(page.getByTestId("brain-status")).toHaveCount(0);
});

test("switching to Layers right after opening is clean (cheap layout; the long-layout case is in perf.spec)", async ({
  page,
}) => {
  const seen = await watchPage(page);
  await page.goto("/?debug=1");
  await openFromLanding(page, TINY);
  await expect(
    page.getByRole("button", { name: "Layers", exact: true }),
  ).toBeVisible();
  await page.keyboard.press("2");
  await expect(
    page.getByRole("button", { name: "Layers", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect(
    page.getByLabel("Activation atlas", { exact: true }),
  ).toBeVisible();
  expect(seen.consoleErrors).toEqual([]);
});

test("a block label opens that block in Neurons", async ({ page }) => {
  await openBrain(page);
  await page
    .getByRole("button", { name: "Open Block 00 in Neurons" })
    .click({ force: true });
  await expect(
    page.getByRole("button", { name: "Neurons", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
});

test("reduced motion: never auto-rotates", async ({ page }) => {
  await openBrain(page);
  await page.waitForTimeout(4000);
  expect((await brain(page))!.rotating).toBe(false);
});

test.describe("motion allowed", () => {
  test.use({ reducedMotion: "no-preference" });
  test("auto-rotates after 4 s idle", async ({ page }) => {
    await openBrain(page);
    await page.waitForTimeout(4000);
    await expect.poll(async () => (await brain(page))!.rotating).toBe(true);
  });
});

test.describe("without WebGL2", () => {
  test("opens in Layers and the Brain option is disabled", async ({ page }) => {
    await page.addInitScript(() => {
      const orig = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function (
        this: HTMLCanvasElement,
        type: string,
        ...rest: unknown[]
      ) {
        if (type === "webgl2") return null;
        return (orig as (...a: unknown[]) => unknown).call(this, type, ...rest);
      } as typeof orig;
    });
    await watchPage(page);
    await page.goto("/?debug=1");
    await openFromLanding(page, TINY);
    const b = page.getByRole("button", { name: "Brain", exact: true });
    await expect(b).toBeDisabled();
    await expect(b).toHaveAttribute("title", "Needs WebGL2");
    await expect(
      page.getByRole("button", { name: "Layers", exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
    await expect(
      page.getByLabel("Activation atlas", { exact: true }),
    ).toBeVisible();
  });
});
