import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import {
  cspViolations,
  hoverUnit,
  openFromLanding,
  sha256,
  waitForCanvas,
  watchPage,
} from "./helpers";
import { LAB_TMP_FILE, LAB_URL } from "./lab-env";

const labOut = (): string =>
  join(readFileSync(LAB_TMP_FILE, "utf8").trim(), "out");

const PROMPT = "Count the stars over the quiet harbour.";
const recordings = (): string[] =>
  readdirSync(labOut()).filter((f) => f.endsWith(".natlas"));
/** Temp files and chunk folders a capture writes while running (the writer's prefix). */
const temps = (): string[] =>
  readdirSync(labOut()).filter((f) => f.startsWith(".natlas-tmp-"));

async function openUnits(page: Page): Promise<void> {
  await waitForCanvas(page);
  await page.keyboard.press("o");
  await expect
    .poll(() => page.evaluate(() => window.__naDebug!.layout()!.view))
    .toBe("units");
}

/** Hover layer 0 unit 0 at the selected (first generated) token, select it, read the value. */
async function readCell(page: Page) {
  await openUnits(page);
  await expect(page.locator(".tok.on")).toHaveCount(1);
  await hoverUnit(page, { layer: 0, unit: 0 });
  await expect(page.locator(".hover-card")).toBeVisible();
  await page.mouse.down();
  await page.mouse.up();
  const value = page.getByTestId("value");
  await expect(value).toHaveText(/^[+−]/);
  const layout = await page.evaluate(() => window.__naDebug!.layout()!);
  return {
    value: (await value.textContent())!,
    token: await page.locator(".tok.on").getAttribute("aria-label"),
    layers: layout.layers,
    widths: layout.widths,
  };
}

test("lab capture, export and the same value in the offline hosted build", async ({
  page,
  browser,
}) => {
  test.setTimeout(120_000);
  const seen = await watchPage(page);
  await page.goto(`${LAB_URL}?debug=1`);
  await expect(page.getByText("Open the local lab")).toBeVisible();
  await page.getByText("Open the local lab").click();

  await page.getByRole("radio", { name: /tiny/ }).check();
  await page.getByLabel("Prompt").fill(PROMPT);
  await page.getByRole("button", { name: "32", exact: true }).click();
  await page.getByRole("button", { name: "Start capture" }).click();

  const answer = page.getByLabel("Generated answer");
  await expect(answer).not.toBeEmpty();
  await expect(page.locator(".lab-step.on")).toHaveText("generating");

  // The atlas opens once saved; the recording was verified on the way in.
  await expect(page.getByText(/Verified/)).toBeVisible({ timeout: 60_000 });
  const files = recordings();
  expect(files).toHaveLength(1);
  const serverFile = join(labOut(), files[0]!);

  const labCell = await readCell(page);

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export" }).click();
  await page.getByRole("button", { name: "Export anyway" }).click();
  const dl = await download;
  const exported = readFileSync((await dl.path())!);
  expect(sha256(exported)).toBe(sha256(readFileSync(serverFile)));
  expect(await cspViolations(page)).toEqual([]);
  expect(
    seen.consoleErrors.filter((e) => /Content Security Policy/i.test(e)),
  ).toEqual([]);

  // The same file, in the hosted static build, with the network off.
  const ctx = await browser.newContext({
    baseURL: "http://127.0.0.1:4173",
    acceptDownloads: true,
  });
  const hosted = await ctx.newPage();
  const seen2 = await watchPage(hosted);
  const api: string[] = [];
  hosted.on("request", (r) => {
    if (r.url().includes("/api/")) api.push(r.url());
  });
  await hosted.goto("/?debug=1");
  await hosted.waitForLoadState("networkidle");
  await ctx.setOffline(true);
  await openFromLanding(hosted, {
    name: "lab.natlas",
    mimeType: "application/octet-stream",
    buffer: exported,
  });
  await expect(hosted.getByText(/Verified/)).toBeVisible();
  const hostedCell = await readCell(hosted);
  expect(hostedCell).toEqual(labCell);
  console.log("same cell value:", JSON.stringify(labCell));
  expect(api).toEqual([]);
  expect(await cspViolations(hosted)).toEqual([]);
  expect(
    seen2.consoleErrors.filter((e) => /Content Security Policy/i.test(e)),
  ).toEqual([]);
  await ctx.close();
});

test("a cancelled capture saves nothing", async ({ page }) => {
  const before = recordings().length;
  await page.goto(`${LAB_URL}#/lab`);
  await page.getByRole("radio", { name: /tiny/ }).check();
  await page.getByLabel("Prompt").fill(PROMPT);
  await page.getByRole("button", { name: "128", exact: true }).click();
  await page.getByRole("button", { name: "Start capture" }).click();
  await expect(page.getByLabel("Generated answer")).not.toBeEmpty();
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(
    page.getByText("Capture cancelled — nothing was saved."),
  ).toBeVisible();
  expect(recordings().length).toBe(before);
  expect(temps()).toEqual([]);
});

const maps = (): string[] =>
  readdirSync(labOut()).filter((f) => f.endsWith(".map.json"));

test("a cancelled map saves nothing, then a map is made, reviewed and saved", async ({
  page,
}) => {
  test.setTimeout(120_000);
  await page.goto(`${LAB_URL}#/lab`);
  await page.getByRole("radio", { name: /tiny/ }).check();

  // Cancel while profiling: no map file, and no temp file next to it.
  await page
    .getByRole("button", { name: "Map this model", exact: true })
    .click();
  await expect(page.getByText(/Rough estimate: about/)).toBeVisible();
  await page.getByRole("button", { name: "Start mapping" }).click();
  await expect(page.getByText(/^probes \d+\/30$/)).toBeVisible();
  await page.getByRole("button", { name: "Cancel mapping" }).click();
  await expect(
    page.getByText(/No map is saved; finished probes are kept/),
  ).toBeVisible();
  expect(maps()).toEqual([]);
  expect(readdirSync(labOut()).filter((f) => f.endsWith(".tmp"))).toEqual([]);

  // A full run, resuming the profiles the cancelled run kept.
  await page
    .getByRole("button", { name: "Map this model", exact: true })
    .click();
  await page.getByRole("button", { name: "Start mapping" }).click();
  const first = page.getByLabel("Name for part 0");
  await expect(first).toBeVisible({ timeout: 90_000 });
  expect(maps()).toEqual(["tiny.map.json"]);
  await expect(page.getByText(/^auto: /).first()).toBeVisible();

  await first.fill("Arithmetic");
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText("reviewed", { exact: true })).toHaveCount(1);
  await page.getByRole("button", { name: "Approve all" }).click();
  await expect(page.getByText("Every part is reviewed.")).toBeVisible();
  await expect(page.getByText(/^auto: /)).toHaveCount(0);
  const doc = JSON.parse(readFileSync(join(labOut(), "tiny.map.json"), "utf8"));
  expect(doc.parts[0]).toMatchObject({ name: "Arithmetic", reviewed: true });
  expect(doc.parts.every((p: { reviewed: boolean }) => p.reviewed)).toBe(true);
});
