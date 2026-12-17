import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import {
  fixture,
  openFileViaPicker,
  openFromLanding,
  watchPage,
  type Violations,
} from "./helpers";

const TINY = fixture("tiny-valid.natlas");
const MAP_FILE = resolve(
  import.meta.dirname,
  "../../../packages/trace-schema/test/fixtures/tiny.map.json",
);
const MAP_BYTES = readFileSync(MAP_FILE);
const OTHER_MODEL = Buffer.from(
  JSON.stringify({
    ...JSON.parse(MAP_BYTES.toString("utf8")),
    model: {
      id: "some-other-model",
      revision: null,
      kind: "mlp",
      widths: [48, 48, 48],
    },
  }),
);
const CAPTION =
  "Illustrative shape. Regions are groups of neurons that fired together on 30 probe prompts; names are guesses from those prompts. Brightness is the value at the selected token.";
const MISMATCH = "This map was made for a different model; showing blocks.";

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
  await expect
    .poll(async () => {
      const b = await brain(page);
      return b !== null && b.points > 0 && b.laidOut >= b.layers;
    })
    .toBe(true);
  return seen;
}

const loadMap = (
  page: Page,
  file: Parameters<typeof openFileViaPicker>[2] = MAP_FILE,
) =>
  openFileViaPicker(
    page,
    () => page.getByRole("button", { name: "Load map…" }).click(),
    file,
  );

async function openWithMap(page: Page): Promise<Violations> {
  const seen = await openBrain(page);
  await loadMap(page);
  await expect(page.getByText(CAPTION)).toBeVisible();
  return seen;
}

test("a matching map lays the brain out as parts, with the caption", async ({
  page,
}) => {
  const seen = await openWithMap(page);
  await expect(page.getByLabel("Part", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Show block", { exact: true })).toBeVisible();
  await expect(
    page.getByRole("button", { name: /^Part: auto: / }).first(),
  ).toBeVisible();
  await expect(page.getByText(MISMATCH)).toHaveCount(0);
  expect(seen.consoleErrors).toEqual([]);
});

test("the Part select pins a part and All parts clears it", async ({
  page,
}) => {
  await openWithMap(page);
  const select = page.getByLabel("Part", { exact: true });
  const id = Number(
    await select.locator("option").nth(1).getAttribute("value"),
  );
  await select.selectOption({ index: 1 });
  await expect(select).toHaveValue(String(id));
  await expect.poll(async () => (await brain(page))!.band).toBe(id);
  await select.selectOption("");
  await expect(select).toHaveValue("");
});

test("Show block switches the groups to blocks", async ({ page }) => {
  await openWithMap(page);
  const block = page.getByLabel("Show block", { exact: true });
  await block.selectOption("1");
  await expect(block).toHaveValue("1");
  await expect.poll(async () => (await brain(page))!.band).toBe(1);
  await block.selectOption("");
  await expect(block).toHaveValue("");
});

test("hovering a neuron shows its part and block", async ({ page }) => {
  await openWithMap(page);
  const pt = await page.evaluate(() =>
    window.__naDebug!.brain()!.clientOf(0, 0),
  );
  expect(pt, "point is on screen").not.toBeNull();
  await page.mouse.move(pt!.x - 3, pt!.y);
  await page.mouse.move(pt!.x, pt!.y);
  await expect
    .poll(async () => (await brain(page))!.hovered)
    .toBeGreaterThan(-1);
  const card = page.locator(".hover-card");
  await expect(card.getByText(/^Part: auto: /)).toBeVisible();
  await expect(card.getByText(/^Block \d+/).first()).toBeVisible();
});

test("Parts active now follows the selected token", async ({ page }) => {
  await openWithMap(page);
  const items = page
    .getByRole("list", { name: "Parts active now" })
    .getByRole("listitem");
  await expect(items.first()).toBeVisible();
  const tok = page.getByText(/^Token \d+ \//);
  /** Part names in rank order, with each bar's width. */
  const panel = () =>
    items.evaluateAll((els) =>
      els.map(
        (e) =>
          `${e.querySelector(".brain-parts-name")?.textContent}|${(e.querySelector(".brain-parts-bar span") as HTMLElement | null)?.style.width}`,
      ),
    );
  const tokenNo = async () =>
    Number(/^Token (\d+) \//.exec((await tok.textContent()) ?? "")?.[1]);
  let prev = await panel();
  expect(prev.length).toBeGreaterThan(0);
  let changed = false;
  for (let i = 0; i < 12 && !changed; i++) {
    const at = await tokenNo();
    await page.keyboard.press("ArrowRight");
    await expect.poll(tokenNo).not.toBe(at);
    const n = await tokenNo();
    await expect
      .poll(async () => (await brain(page))!.colouredPosition)
      .toBe(n);
    try {
      await expect.poll(panel, { timeout: 1500 }).not.toEqual(prev);
      changed = true;
    } catch {
      prev = await panel();
    }
  }
  expect(changed, "the panel changes as the token changes").toBe(true);
});

test("a map for another model falls back to blocks with a status", async ({
  page,
}) => {
  const seen = await openBrain(page);
  await loadMap(page, {
    name: "other.map.json",
    mimeType: "application/json",
    buffer: OTHER_MODEL,
  });
  await expect(page.getByText(MISMATCH)).toBeVisible();
  await expect(page.getByText(CAPTION)).toHaveCount(0);
  await expect(
    page.getByText(/^Illustrative shape\. Each dot is a neuron/),
  ).toBeVisible();
  await expect(page.getByLabel("Part", { exact: true })).toHaveCount(0);
  expect(seen.consoleErrors).toEqual([]);
});

test("a recording without a map keeps the blocks layout", async ({ page }) => {
  const seen = await openBrain(page);
  await expect(
    page.getByText(/^Illustrative shape\. Each dot is a neuron/),
  ).toBeVisible();
  await expect(page.getByText(CAPTION)).toHaveCount(0);
  await expect(page.getByLabel("Part", { exact: true })).toHaveCount(0);
  await expect(page.getByLabel("Show block", { exact: true })).toHaveCount(0);
  await expect(page.getByTestId("parts-active")).toHaveCount(0);
  expect(seen.consoleErrors).toEqual([]);
});
