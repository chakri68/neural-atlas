import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { CSP } from "../csp";
import {
  cspViolations,
  expected,
  fixture,
  fmt,
  hoverUnit,
  openFromLanding,
  sha256,
  settledTextures,
  textures,
  waitForCanvas,
  watchPage,
  workers,
} from "./helpers";

const TINY = fixture("tiny-valid.natlas");

test("opens the synthetic example, hovers, steps, exports, reopens and closes", async ({
  page,
}) => {
  const seen = await watchPage(page);
  await page.goto("/?debug=1");

  // The CSP meta is really in the served HTML (not just in the DOM after scripts).
  const html = await (await page.request.get("/")).text();
  expect(html).toMatch(/http-equiv="Content-Security-Policy"/);
  expect(
    await page
      .locator('meta[http-equiv="Content-Security-Policy"]')
      .getAttribute("content"),
  ).toBe(CSP);

  // Production gallery shows only the shipped synthetic card.
  await expect(page.locator(".gallery-card")).toHaveCount(1);
  await page.getByRole("button", { name: /Tiny synthetic/ }).click();
  await waitForCanvas(page);

  // First generated token is selected, notice visible, overview first.
  await expect(
    page
      .getByText("Shows recorded activations, not explanations or causes.")
      .last(),
  ).toBeVisible();
  await expect
    .poll(() => page.evaluate(() => window.__naDebug!.layout()!.view))
    .toBe("overview");
  const selected = page.locator(".tok.on");
  await expect(selected).toHaveCount(1);
  const firstGen = await page.evaluate(() => {
    const groups = document.querySelectorAll(".group");
    return groups[1]?.querySelector(".tok")?.getAttribute("aria-label");
  });
  await expect(selected).toHaveAttribute("aria-label", firstGen!);

  // Units view.
  await page.keyboard.press("o");
  await expect
    .poll(() => page.evaluate(() => window.__naDebug!.layout()!.view))
    .toBe("units");
  const fresh = await settledTextures(page);
  expect(fresh).toBeGreaterThan(0);
  expect(await cspViolations(page)).toEqual([]);
  expect(
    seen.consoleErrors.filter((e) => /Content Security Policy/i.test(e)),
  ).toEqual([]);

  // Token 0, hover layer 0 unit 28.
  await page.getByRole("button", { name: /^Token 0:/ }).click();
  const head = expected.stats_headline.layer0_max;
  expect(head.position).toBe(0);
  await hoverUnit(page, { layer: 0, unit: head.unit });
  await expect(page.locator(".hover-card")).toContainText(fmt(head.value));

  // Select it: inspector shows the same value.
  await page.mouse.down();
  await page.mouse.up();
  // Shortest decimal that round-trips the stored float16 (0.028778076171875).
  await expect(page.getByTestId("value")).toHaveText("+0.02878");

  // Last token is not recorded: hover card and inspector say so, never zero.
  const last = page.locator(".toks .tok").last();
  await last.click();
  await expect(page.locator(".inspector")).toContainText("Not recorded");
  await hoverUnit(page, { layer: 0, unit: head.unit });
  await expect(page.locator(".hover-card")).toContainText("Not recorded");
  await expect(page.locator(".hover-card")).not.toContainText("0.000");

  // Space advances the position (from token 0).
  await page.getByRole("button", { name: /^Token 0:/ }).click();
  await expect(page.getByText(/^Token 0 \//)).toBeVisible();
  await page.evaluate(() => (document.activeElement as HTMLElement).blur());
  await page.keyboard.press(" ");
  await expect(page.getByText(/^Token [1-9]\d* \//)).toBeVisible();
  await page.keyboard.press(" ");

  // Export is the original bytes.
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export" }).click();
  const dl = await download;
  const path = await dl.path();
  expect(sha256(readFileSync(path))).toBe(sha256(readFileSync(TINY)));
  expect(dl.suggestedFilename()).toBe("tiny-synthetic.natlas");

  // Second recording through the file input: one worker, no leaked textures.
  expect(await workers(page)).toBe(1);
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Open", exact: true }).click();
  await (await chooser).setFiles(TINY);
  await expect(page.getByText("tiny-valid.natlas")).toBeVisible();
  await waitForCanvas(page);
  expect(await workers(page)).toBe(1);
  // A fresh recording opens on the overview; switch to units for a like-for-like count.
  await page.keyboard.press("o");
  await expect.poll(() => textures(page)).toBe(fresh);

  // Back to the landing page: everything is released.
  await page.getByRole("link", { name: "NEURAL ATLAS" }).first().click();
  await expect.poll(() => workers(page)).toBe(0);
  await expect.poll(() => textures(page)).toBe(0);
  expect(await cspViolations(page)).toEqual([]);
});

test.describe("bad files", () => {
  test("bad checksum: damaged message, nothing drawn", async ({ page }) => {
    await page.goto("/?debug=1");
    await openFromLanding(page, fixture("tiny-bad-checksum.natlas"));
    const alert = page.getByRole("alert");
    await expect(alert).toContainText("This recording is damaged:");
    await expect(alert).toContainText("doesn't match its checksum.");
    await expect(alert).toContainText(/\.(json|safetensors)|\//);
    expect(await textures(page)).toBe(0);
    await expect.poll(() => workers(page)).toBe(0);
    await expect(page.locator("canvas")).toHaveCount(0);
  });

  test("newer version: version message", async ({ page }) => {
    await page.goto("/?debug=1");
    await openFromLanding(page, fixture("tiny-bad-version.natlas"));
    await expect(page.getByRole("alert")).toContainText(
      /This recording was made by a newer version of Neural Atlas \(format .+\)\. Update the viewer to open it\./,
    );
    expect(await textures(page)).toBe(0);
  });

  for (const name of ["tiny-bad-path.natlas", "tiny-bad-shape.natlas"]) {
    test(`${name}: not valid, nothing drawn`, async ({ page }) => {
      await page.goto("/?debug=1");
      await openFromLanding(page, fixture(name));
      await expect(page.getByRole("alert")).toContainText(
        "This file isn't a valid Neural Atlas recording.",
      );
      expect(await textures(page)).toBe(0);
      await expect.poll(() => workers(page)).toBe(0);
      await expect(page.locator("canvas")).toHaveCount(0);
    });
  }

  test("random bytes named .natlas: not valid", async ({ page }) => {
    await page.goto("/?debug=1");
    const buffer = Buffer.from(
      Array.from({ length: 4096 }, (_, i) => (i * 131 + 17) % 256),
    );
    await openFromLanding(page, {
      name: "random.natlas",
      mimeType: "application/octet-stream",
      buffer,
    });
    await expect(page.getByRole("alert")).toContainText(
      "This file isn't a valid Neural Atlas recording.",
    );
    expect(await textures(page)).toBe(0);
  });
});

test("opening a second file right after the first never shows an error", async ({
  page,
}) => {
  await page.goto("/?debug=1");
  await openFromLanding(page, TINY);
  // Do not wait for the canvas or "Verified": the second open starts while the first workspace
  // may still be verifying. (The deterministic race is covered by App.reopen.test.tsx.)
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Open", exact: true }).click();
  await (await chooser).setFiles(TINY);
  await waitForCanvas(page);
  await expect(page.getByText("Verified")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect.poll(() => workers(page)).toBe(1);
});
