import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import {
  cspViolations,
  fixture,
  sha256,
  openFromLanding,
  waitForCanvas,
  watchPage,
} from "./helpers";

test("a file opens, navigates and replays offline with no requests", async ({
  page,
  context,
}) => {
  const seen = await watchPage(page);
  // The hosted build never contacts the local lab API.
  const apiRequests: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/")) apiRequests.push(r.url());
  });
  await page.goto("/?debug=1");
  await expect(
    page.getByRole("button", { name: /Open file/ }).first(),
  ).toBeVisible();
  // Let fonts and the lazy gallery index settle, then cut the network.
  await page.waitForLoadState("networkidle");
  expect(apiRequests).toEqual([]);
  await context.setOffline(true);

  const requests: string[] = [];
  page.on("request", (r) => {
    const u = r.url();
    if (!u.startsWith("blob:") && !u.startsWith("data:")) requests.push(u);
  });
  const workerRequests: string[] = [];
  page.on("worker", (w) => workerRequests.push(w.url()));

  await openFromLanding(page, fixture("tiny-valid.natlas"));
  await waitForCanvas(page);

  // Navigate: overview <-> units, zoom, step, replay.
  await page.keyboard.press("o");
  await expect
    .poll(() => page.evaluate(() => window.__naDebug!.layout()!.view))
    .toBe("units");
  await page.keyboard.press("+");
  await page.keyboard.press("-");
  await page.keyboard.press("f");
  await page.keyboard.press("o");
  await expect
    .poll(() => page.evaluate(() => window.__naDebug!.layout()!.view))
    .toBe("overview");
  await page.getByRole("button", { name: /^Token 0:/ }).click();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowLeft");
  await page.evaluate(() => (document.activeElement as HTMLElement).blur());
  await page.keyboard.press(" ");
  const label = page.locator(".controls").getByText(/^Token \d+ \//);
  const before = await label.textContent();
  await expect.poll(() => label.textContent()).not.toBe(before);
  await page.keyboard.press(" ");
  await expect(page.getByText(/Verified/)).toBeVisible();

  // Docs work offline too.
  await page.evaluate(() => (window.location.hash = "#/docs"));
  await expect(page.locator(".docs")).toBeVisible();

  expect(requests, "no network requests leave the origin").toEqual([]);
  expect(seen.consoleErrors).toEqual([]);
  expect(await cspViolations(page)).toEqual([]);
});

test("export works offline and returns the original bytes", async ({
  page,
  context,
}) => {
  await watchPage(page);
  await page.goto("/?debug=1");
  await page.waitForLoadState("networkidle");
  await context.setOffline(true);
  const file = fixture("tiny-valid.natlas");
  await openFromLanding(page, file);
  await waitForCanvas(page);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export" }).click();
  const dl = await download;
  expect(sha256(readFileSync((await dl.path())!))).toBe(
    sha256(readFileSync(file)),
  );
  expect(dl.suggestedFilename()).toBe("tiny-valid.natlas");
});
