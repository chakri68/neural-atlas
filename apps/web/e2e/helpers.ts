import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, type Page } from "@playwright/test";

export const FIXTURES = resolve(
  import.meta.dirname,
  "../../../examples/fixtures",
);
export const fixture = (name: string): string => resolve(FIXTURES, name);
export const sha256 = (buf: Buffer): string =>
  createHash("sha256").update(buf).digest("hex");

export const expected = JSON.parse(
  readFileSync(fixture("expected.json"), "utf8"),
) as {
  stats_headline: {
    layer0_max: { value: number; position: number; unit: number };
  };
};

/** Same format as the app: sign + 4 significant figures, U+2212 for minus. */
export const fmt = (v: number): string =>
  `${v < 0 ? "−" : "+"}${Math.abs(v).toPrecision(4)}`;

export interface Violations {
  csp: unknown[];
  consoleErrors: string[];
}

/**
 * Collects CSP violations (`securitypolicyviolation`, plus console errors that mention the
 * Content Security Policy) and every console error. Call before `page.goto`.
 */
export async function watchPage(page: Page): Promise<Violations> {
  const out: Violations = { csp: [], consoleErrors: [] };
  await page.addInitScript(() => {
    const w = window as unknown as { __cspViolations: unknown[] };
    w.__cspViolations = [];
    document.addEventListener("securitypolicyviolation", (e) => {
      w.__cspViolations.push({
        directive: e.violatedDirective,
        blocked: e.blockedURI,
        source: e.sourceFile,
      });
    });
  });
  page.on("console", (m) => {
    if (m.type() === "error") out.consoleErrors.push(m.text());
  });
  page.on("pageerror", (e) =>
    out.consoleErrors.push(`pageerror: ${e.message}`),
  );
  return out;
}

export const cspViolations = (page: Page): Promise<unknown[]> =>
  page.evaluate(
    () => (window as unknown as { __cspViolations: unknown[] }).__cspViolations,
  );

export async function openFileViaPicker(
  page: Page,
  opener: () => Promise<void>,
  file: string | { name: string; mimeType: string; buffer: Buffer },
): Promise<void> {
  const chooser = page.waitForEvent("filechooser");
  await opener();
  await (await chooser).setFiles(file);
}

export const openFromLanding = (
  page: Page,
  file: Parameters<typeof openFileViaPicker>[2],
) =>
  openFileViaPicker(
    page,
    () =>
      page
        .getByRole("button", { name: /Open file/ })
        .first()
        .click(),
    file,
  );

export const textures = (page: Page): Promise<number> =>
  page.evaluate(() => window.__naDebug!.textures());
export const workers = (page: Page): Promise<number> =>
  page.evaluate(() => window.__naDebug!.workers());

/**
 * Recordings open in Brain when WebGL2 exists. Specs that test the atlas want Layers, so this
 * presses `2` once the workspace is up, unless the view was already changed.
 */
export async function showLayers(page: Page): Promise<void> {
  const brain = page.getByRole("button", { name: "Brain", exact: true });
  await expect(brain).toBeVisible();
  if ((await brain.getAttribute("aria-pressed")) === "true")
    await page.keyboard.press("2");
}

/** Waits until the canvas has drawn: textures exist and the hook knows the layout. */
export async function waitForCanvas(page: Page): Promise<void> {
  await showLayers(page);
  await expect(
    page.getByLabel("Activation atlas", { exact: true }),
  ).toBeVisible();
  await expect
    .poll(() => page.evaluate(() => window.__naDebug?.layout() != null))
    .toBe(true);
  await expect.poll(() => textures(page)).toBeGreaterThan(0);
}

export async function hoverUnit(
  page: Page,
  cell: { layer: number; unit: number },
): Promise<void> {
  const pt = await page.evaluate(
    (c) => window.__naDebug!.cellToClient(c),
    cell,
  );
  expect(pt, "cell is on screen").not.toBeNull();
  await page.mouse.move(pt!.x - 3, pt!.y);
  await page.mouse.move(pt!.x, pt!.y);
}

/** Waits until the texture count stops changing between polls, then returns it. */
export async function settledTextures(page: Page): Promise<number> {
  let prev = -1;
  await expect
    .poll(
      async () => {
        const n = await textures(page);
        const same = n === prev && n > 0;
        prev = n;
        return same;
      },
      { intervals: [150] },
    )
    .toBe(true);
  return prev;
}
