import { expect, test } from "@playwright/test";
import {
  cspViolations,
  fixture,
  openFromLanding,
  waitForCanvas,
  watchPage,
} from "./helpers";

test("a file opens, navigates and replays offline with no requests", async ({
  page,
  context,
}) => {
  const seen = await watchPage(page);
  await page.goto("/?debug=1");
  await expect(
    page.getByRole("button", { name: /Open file/ }).first(),
  ).toBeVisible();
  // Let fonts and the lazy gallery index settle, then cut the network.
  await page.waitForLoadState("networkidle");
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
  await page.keyboard.press(" ");
  await page.waitForTimeout(600);
  await page.keyboard.press(" ");
  await expect(page.getByText(/Verified/)).toBeVisible();

  // Docs work offline too.
  await page.evaluate(() => (window.location.hash = "#/docs"));
  await expect(page.locator(".docs")).toBeVisible();

  expect(requests, "no network requests leave the origin").toEqual([]);
  expect(seen.consoleErrors).toEqual([]);
  expect(await cspViolations(page)).toEqual([]);
});
