import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchSnapshot } from "./api";

const snap = (cd: string | null) =>
  vi.stubGlobal(
    "fetch",
    vi.fn(() =>
      Promise.resolve(
        new Response(new Uint8Array([1]), {
          headers: cd === null ? {} : { "content-disposition": cd },
        }),
      ),
    ),
  );
afterEach(() => vi.unstubAllGlobals());

describe("fetchSnapshot filename", () => {
  const cases: [string, string | null, string][] = [
    ["quoted", 'attachment; filename="a-b.natlas"', "a-b.natlas"],
    ["unquoted", "attachment; filename=a-b.natlas", "a-b.natlas"],
    [
      "filename* wins and is decoded",
      "attachment; filename=\"x.natlas\"; filename*=UTF-8''caf%C3%A9.natlas",
      "café.natlas",
    ],
    [
      "bad percent-encoding falls back",
      "attachment; filename*=UTF-8''%E0%A4%A",
      "run9.natlas",
    ],
    [
      "path is reduced to its basename",
      'attachment; filename="../../etc/p.natlas"',
      "p.natlas",
    ],
    ["backslash path", 'attachment; filename="..\\..\\q.natlas"', "q.natlas"],
    [
      "leading dot dropped",
      'attachment; filename=".hidden.natlas"',
      "hidden.natlas",
    ],
    [
      "control characters dropped",
      "attachment; filename*=UTF-8''a%00b%0A.natlas",
      "ab.natlas",
    ],
    [
      "wrong extension falls back",
      'attachment; filename="evil.exe"',
      "run9.natlas",
    ],
    ["missing header falls back", null, "run9.natlas"],
  ];
  for (const [name, cd, want] of cases)
    it(name, async () => {
      snap(cd);
      expect((await fetchSnapshot("run9")).filename).toBe(want);
    });
});
