import { expect, test, type Page } from "@playwright/test";
import { openFromLanding, waitForCanvas, watchPage } from "./helpers";

// Playwright runs with reduced motion globally; this spec checks the animated path.
test.use({ reducedMotion: "no-preference" });

/** Stretches view transitions to 2 s so a running one can be sampled deterministically. */
const slowTransitions = (page: Page) =>
  page.addStyleTag({
    content:
      "::view-transition-group(*), ::view-transition-old(*), ::view-transition-new(*) { animation-duration: 2s !important; }",
  });

const layout = (page: Page) => page.evaluate(() => window.__naDebug!.layout());

async function openExample(page: Page) {
  const seen = await watchPage(page);
  await page.goto("/?debug=1");
  await page.getByRole("button", { name: /Tiny synthetic/ }).click();
  await waitForCanvas(page);
  return seen;
}

const tokenReadout = async (page: Page) => {
  const text = await page.getByText(/^Token \d+ \/ \d+$/).textContent();
  const m = /^Token (\d+) \/ (\d+)$/.exec(text ?? "");
  return { position: Number(m![1]), last: Number(m![2]) };
};

/** Waits two animation frames (view-transition pseudo animations start about a frame after
 * `ready`), then counts the document's animations; `vt` counts only view-transition ones. */
const animationCounts = (page: Page) =>
  page.evaluate(async () => {
    await new Promise<void>((r) =>
      requestAnimationFrame(() => requestAnimationFrame(() => r())),
    );
    const all = document.getAnimations();
    const vt = all.filter((a) =>
      (a.effect as KeyframeEffect | null)?.pseudoElement?.startsWith(
        "::view-transition",
      ),
    );
    return { all: all.length, vt: vt.length };
  });

/** Lets entrance transitions from opening a file finish, so only the next change is measured. */
const settleAnimations = (page: Page) =>
  expect
    .poll(() => page.evaluate(() => document.getAnimations().length))
    .toBe(0);

test("panels and notice animate to the right end state", async ({ page }) => {
  const seen = await openExample(page);
  await slowTransitions(page);
  const left = page.getByRole("button", { name: /model navigator/ });
  const right = page.getByRole("button", { name: /inspector/ });
  await expect(left).toHaveAttribute("aria-pressed", "true");
  await expect(right).toHaveAttribute("aria-pressed", "true");

  // Triple toggle: state is checked after every press; press 2 lands mid-transition.
  const leftPanel = page.locator("aside.sidebar.left");
  await settleAnimations(page);
  await left.click();
  await expect(leftPanel).toHaveCount(0);
  expect((await animationCounts(page)).vt).toBeGreaterThan(0);
  await left.click();
  await expect(leftPanel).toBeVisible();
  await left.click();
  await expect(leftPanel).toHaveCount(0);
  await expect(left).toHaveAttribute("aria-pressed", "false");
  await left.click();
  await expect(left).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("aside.sidebar.left")).toBeVisible();

  // The right panel too: double toggle returns to open, one more closes it.
  await right.click();
  await right.click();
  await expect(right).toHaveAttribute("aria-pressed", "true");
  await right.click();
  await expect(right).toHaveAttribute("aria-pressed", "false");
  await right.click();
  await expect(right).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("aside.sidebar").last()).toBeVisible();

  const notice = page.getByText(
    "Shows recorded activations, not explanations or causes.",
  );
  await expect(notice.last()).toBeVisible();
  await page.getByRole("button", { name: "Dismiss notice" }).click();
  await expect(notice).toHaveCount(0);

  expect(seen.consoleErrors).toEqual([]);
});

test("rapid stepping ends on the latest token", async ({ page }) => {
  const seen = await openExample(page);
  await page.keyboard.press("o");
  await expect.poll(async () => (await layout(page))!.view).toBe("units");
  await page.keyboard.press("f");

  // Start at token 0 and step 12 times: the example records tokens 0-12 (13 is hatched).
  await page.getByRole("button", { name: /^Token 0:/ }).click();
  await expect.poll(async () => (await tokenReadout(page)).position).toBe(0);
  const STEPS = 12;
  for (let i = 0; i < STEPS; i++) await page.keyboard.press("ArrowRight");
  const target = STEPS;

  await expect
    .poll(async () => (await tokenReadout(page)).position, { timeout: 5000 })
    .toBe(target);
  await expect
    .poll(
      async () => {
        const shown = (await layout(page))!.shownPositions;
        const live = shown.filter((p): p is number => p !== null);
        return live.length > 0 && live.every((p) => p === target);
      },
      { timeout: 10_000 },
    )
    .toBe(true);
  await expect.poll(async () => (await layout(page))!.ticking).toBe(false);
  // No cross-fade is left on a backing sprite.
  expect((await layout(page))!.backPositions.every((p) => p === null)).toBe(
    true,
  );
  expect(seen.consoleErrors).toEqual([]);
});

test("a single step shows the previous token on the backing sprite mid-fade", async ({
  page,
}) => {
  const seen = await openExample(page);
  await page.keyboard.press("o");
  await expect.poll(async () => (await layout(page))!.view).toBe("units");
  await page.keyboard.press("f");
  await page.getByRole("button", { name: /^Token 0:/ }).click();
  await expect
    .poll(async () => (await layout(page))!.shownPositions)
    .toEqual([0, 0, 0]);
  await expect.poll(async () => (await layout(page))!.ticking).toBe(false);

  // Sample every frame from before the key press, so the 120 ms fade cannot be missed.
  const sampler = page.evaluate(
    () =>
      new Promise<(number | null)[][]>((resolve) => {
        const frames: (number | null)[][] = [];
        const t0 = performance.now();
        const tick = () => {
          frames.push(window.__naDebug!.layout()!.backPositions);
          if (performance.now() - t0 > 600) resolve(frames);
          else requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
      }),
  );
  await page.keyboard.press("ArrowRight");
  const frames = await sampler;
  expect(frames.some((f) => f.includes(0))).toBe(true);
  expect(frames.flat().every((p) => p === null || p === 0)).toBe(true);
  await expect
    .poll(async () => (await layout(page))!.backPositions)
    .toEqual([null, null, null]);
  expect(seen.consoleErrors).toEqual([]);
});

test("view switch and back", async ({ page }) => {
  const seen = await openExample(page);
  await expect.poll(async () => (await layout(page))!.view).toBe("overview");
  await expect.poll(async () => (await layout(page))!.ticking).toBe(false);
  const before = await layout(page);

  await page.keyboard.press("o");
  await page.keyboard.press("o");
  await expect.poll(async () => (await layout(page))!.view).toBe("overview");
  await expect.poll(async () => (await layout(page))!.ticking).toBe(false);
  expect(await layout(page)).toEqual(before);
  expect(seen.consoleErrors).toEqual([]);
});

test("navigating away mid-transition is clean", async ({ page }) => {
  const seen = await openExample(page);
  await slowTransitions(page);
  await settleAnimations(page);
  await page.getByRole("button", { name: /model navigator/ }).click();
  expect((await animationCounts(page)).vt).toBeGreaterThan(0);
  await page.locator("a.brand").click();
  await expect(
    page.getByRole("button", { name: /Tiny synthetic/ }),
  ).toBeVisible();
  await expect(page.locator("canvas")).toHaveCount(0);
  expect(seen.consoleErrors).toEqual([]);
});

test("an invalid file opens the error screen and back returns to landing", async ({
  page,
}) => {
  const seen = await watchPage(page);
  await page.goto("/");
  await openFromLanding(page, {
    name: "notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("not a recording"),
  });
  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page).toHaveURL(/#\/view$/);
  await page.goBack();
  await expect(
    page.getByRole("button", { name: /Tiny synthetic/ }),
  ).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(seen.consoleErrors).toEqual([]);
});

test("reduced motion makes changes instant", async ({ page }) => {
  const seen = await openExample(page);
  await settleAnimations(page);
  const toggle = page.getByRole("button", { name: /model navigator/ });

  // Control: with motion on, the same toggle does start animations.
  await toggle.click();
  expect((await animationCounts(page)).all).toBeGreaterThan(0);
  await expect(page.locator("aside.sidebar.left")).toHaveCount(0);
  await settleAnimations(page);

  await page.emulateMedia({ reducedMotion: "reduce" });
  await toggle.click();
  expect((await animationCounts(page)).all).toBe(0);
  await expect(page.locator("aside.sidebar.left")).toBeVisible();
  expect(seen.consoleErrors).toEqual([]);
});
