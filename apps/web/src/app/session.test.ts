import { createHash } from "node:crypto";
import { Blob as NodeBlob, File as NodeFile } from "node:buffer";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createHandlers } from "../trace/handlers";
import { ArchiveTraceProvider } from "../trace/provider";
import { serve } from "../trace/rpc";
// Mimics the real helper: the first call while deferring is applied late (the browser runs the
// callback in a later task); calls made while one is pending run at once (a transition is running).
const vt = vi.hoisted(() => ({
  defer: false,
  queue: [] as (() => void)[],
}));
vi.mock("./motion", () => ({
  prefersReducedMotion: () => false,
  withViewTransition: vi.fn((update: () => void) => {
    if (vt.defer && vt.queue.length === 0) vt.queue.push(update);
    else update();
  }),
}));
const flushLate = () => vt.queue.splice(0).forEach((u) => u());

import { withViewTransition } from "./motion";
import {
  cancelOpen,
  closeSession,
  dismissToast,
  getToast,
  subscribe,
  downloadBlob,
  exportRecording,
  failSession,
  getSession,
  openRecording,
  setProviderFactory,
} from "./session";

// jsdom rewrites import.meta.url, so resolve fixtures from the package directory (cwd).
const fixture = (name: string): Uint8Array =>
  new Uint8Array(
    readFileSync(resolve(process.cwd(), "../../examples/fixtures", name)),
  );

const created: ArchiveTraceProvider[] = [];
function inProcess() {
  const p = new ArchiveTraceProvider(() => {
    const { port1, port2 } = new MessageChannel();
    serve(port2, createHandlers());
    return {
      port: port1,
      terminate: () => {
        port1.close();
        port2.close();
      },
    };
  });
  created.push(p);
  return p;
}

// jsdom's File cannot cross a MessageChannel; Node's can (as a browser File does to a Worker).
const fileOf = (name: string, bytes = fixture(name)) =>
  new NodeFile([bytes as unknown as ArrayBuffer], name) as unknown as File;
const sha = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");

beforeEach(() => {
  created.length = 0;
  setProviderFactory(inProcess);
  window.location.hash = "#/";
});
afterEach(() => {
  vt.defer = false;
  vt.queue.length = 0;
  closeSession();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("openRecording", () => {
  it("opening a recording switches screens through withViewTransition", async () => {
    vi.mocked(withViewTransition).mockClear();
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    // loading screen, then the workspace
    expect(withViewTransition).toHaveBeenCalledTimes(2);
    expect(getSession().status).toBe("open");
  });

  it("opens a file, routes to #/view and holds the summary", async () => {
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const s = getSession();
    expect(s.status).toBe("open");
    if (s.status === "open") expect(s.summary.tokens).toHaveLength(14);
    expect(window.location.hash).toBe("#/view");
  });

  it("closes the previous provider when a second recording opens", async () => {
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const first = created[0]!;
    const close = vi.spyOn(first, "close");
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    expect(close).toHaveBeenCalledTimes(1);
    expect(created).toHaveLength(2);
  });

  it("closeSession closes the provider and returns to idle", async () => {
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const close = vi.spyOn(created[0]!, "close");
    closeSession();
    expect(close).toHaveBeenCalled();
    expect(getSession().status).toBe("idle");
  });

  it("routes a version-2 recording to the exact version message", async () => {
    await openRecording({ file: fileOf("tiny-bad-version.natlas") });
    const s = getSession();
    expect(s.status).toBe("error");
    if (s.status === "error") {
      expect(s.message).toMatch(
        /^This recording was made by a newer version of Neural Atlas \(format 2\)\. Update the viewer to open it\.$/,
      );
    }
    expect(window.location.hash).toBe("#/view");
  });

  it("routes a bad-path recording to the invalid message, details kept", async () => {
    await openRecording({ file: fileOf("tiny-bad-path.natlas") });
    const s = getSession();
    expect(s.status).toBe("error");
    if (s.status === "error") {
      expect(s.message).toBe("This file isn't a valid Neural Atlas recording.");
      expect(s.details.length).toBeGreaterThan(0);
    }
  });

  it("rejects files that are not .natlas without opening them", async () => {
    await openRecording({ file: new File(["hello"], "notes.txt") });
    const s = getSession();
    expect(s.status).toBe("error");
    if (s.status === "error")
      expect(s.message).toBe("This file isn't a valid Neural Atlas recording.");
    expect(created).toHaveLength(0);
  });

  it("leaves an open recording untouched when a non-.natlas file arrives, and toasts", async () => {
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const before = getSession();
    const close = vi.spyOn(created[0]!, "close");
    await openRecording({ file: new File(["x"], "notes.txt") });
    expect(getSession()).toBe(before);
    expect(close).not.toHaveBeenCalled();
    expect(created).toHaveLength(1);
    expect(getToast()).toBe("Only .natlas recordings can be opened.");
    dismissToast();
    expect(getToast()).toBeNull();
  });

  it("reports a damaged recording via fail()", async () => {
    const { failSession } = await import("./session");
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const { NatlasError } = await import("../trace/errors");
    failSession(new NatlasError("damaged", { entry: "tensors/x.safetensors" }));
    const s = getSession();
    expect(s.status).toBe("error");
    if (s.status === "error")
      expect(s.message).toBe(
        "This recording is damaged: tensors/x.safetensors doesn't match its checksum.",
      );
  });
});

describe("deferred screen switches", () => {
  it("a late loading update never overwrites a newer open", async () => {
    vt.defer = true;
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    expect(getSession().status).toBe("open");
    flushLate();
    expect(getSession().status).toBe("open");
    expect(window.location.hash).toBe("#/view");
  });

  it("a late loading update does not clobber progress", async () => {
    const bytes = fixture("tiny-valid.natlas");
    vi.stubGlobal("Blob", NodeBlob);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (u: string) => {
        const r = new Response(bytes as BodyInit, {
          headers: { "content-length": String(bytes.length) },
        });
        Object.defineProperty(r, "url", { value: new URL(u, location.href) });
        return r;
      }),
    );
    vt.defer = true;
    const seen: (number | null)[] = [];
    const unsub = subscribe(() => {
      const s = getSession();
      if (s.status === "loading") seen.push(s.progress);
    });
    await openRecording({ url: "./examples/a.natlas", name: "a" });
    const before = seen.length;
    flushLate();
    unsub();
    expect(seen.length).toBe(before);
    expect(getSession().status).toBe("open");
  });

  it("a late update from a superseded open is dropped", async () => {
    vt.defer = true;
    const p = openRecording({ file: fileOf("tiny-valid.natlas") });
    closeSession();
    flushLate();
    await p;
    expect(getSession().status).toBe("idle");
    expect(window.location.hash).toBe("#/");
  });

  it("failSession switches to the error screen through withViewTransition", () => {
    vi.mocked(withViewTransition).mockClear();
    failSession(new Error("boom"), "x");
    expect(withViewTransition).toHaveBeenCalledTimes(1);
    expect(getSession().status).toBe("error");
  });

  it("a late error update does not overwrite a newer close", () => {
    vt.defer = true;
    failSession(new Error("boom"), "x");
    closeSession();
    flushLate();
    expect(getSession().status).toBe("idle");
  });
});

describe("fetching by URL", () => {
  it("fetches same-origin, reports progress and opens", async () => {
    const bytes = fixture("tiny-valid.natlas");
    vi.stubGlobal("Blob", NodeBlob); // see fileOf: jsdom Blobs cannot reach the in-process worker
    vi.stubGlobal(
      "fetch",
      vi.fn(async (u: string) => {
        const r = new Response(bytes as BodyInit, {
          headers: { "content-length": String(bytes.length) },
        });
        Object.defineProperty(r, "url", { value: new URL(u, location.href) });
        return r;
      }),
    );
    const seen: (number | null)[] = [];
    const unsub = (await import("./session")).subscribe(() => {
      const s = getSession();
      if (s.status === "loading") seen.push(s.progress);
    });
    await openRecording({ url: "./examples/tiny-synthetic.natlas", name: "t" });
    unsub();
    expect(getSession().status).toBe("open");
    expect(seen.length).toBeGreaterThan(0);
  });

  it("saves a listed example by sha256 and opens it from the saved copy next time", async () => {
    const bytes = fixture("tiny-valid.natlas");
    vi.stubGlobal("Blob", NodeBlob);
    const store = new Map<string, Response>();
    const cache = {
      match: async (r: Request | string) =>
        store.get(typeof r === "string" ? r : r.url)?.clone(),
      put: async (r: Request | string, res: Response) => {
        store.set(typeof r === "string" ? r : r.url, res);
      },
      delete: async (r: Request | string) =>
        store.delete(typeof r === "string" ? r : r.url),
      keys: async () => [...store.keys()].map((u) => new Request(u)),
    };
    vi.stubGlobal("caches", { open: async () => cache });
    const f = vi.fn(async (u: string) => {
      const r = new Response(bytes as BodyInit);
      Object.defineProperty(r, "url", { value: new URL(u, location.href) });
      return r;
    });
    vi.stubGlobal("fetch", f);
    const src = {
      url: "./examples/capital.natlas",
      name: "capital.natlas",
      sha256: sha(bytes),
    };
    await openRecording(src);
    expect(getSession().status).toBe("open");
    expect(f).toHaveBeenCalledTimes(1);
    expect(store.size).toBe(1);
    await openRecording(src);
    expect(getSession().status).toBe("open");
    expect(f).toHaveBeenCalledTimes(1);
  });

  it("never saves a local file", async () => {
    const put = vi.fn();
    vi.stubGlobal("caches", { open: async () => ({ put }) });
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    expect(getSession().status).toBe("open");
    expect(put).not.toHaveBeenCalled();
  });

  it("refuses URLs on another origin without fetching", async () => {
    const f = vi.fn();
    vi.stubGlobal("fetch", f);
    await openRecording({ url: "https://evil.example/x.natlas", name: "x" });
    expect(f).not.toHaveBeenCalled();
    expect(getSession().status).toBe("error");
  });

  it("refuses protocol-relative and javascript: URLs without fetching", async () => {
    const f = vi.fn();
    vi.stubGlobal("fetch", f);
    await openRecording({ url: "//evil.example/x.natlas", name: "x" });
    expect(getSession().status).toBe("error");
    await openRecording({ url: "javascript:alert(1)", name: "x" });
    expect(getSession().status).toBe("error");
    expect(f).not.toHaveBeenCalled();
  });

  it("refuses a response whose final URL is cross-origin", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        const r = new Response(new Uint8Array(4) as BodyInit);
        Object.defineProperty(r, "url", { value: "https://evil.example/x" });
        return r;
      }),
    );
    await openRecording({ url: "./examples/a.natlas", name: "a" });
    expect(getSession().status).toBe("error");
  });

  it("fetches with redirect: error", async () => {
    const f = vi.fn(async () => new Response("", { status: 404 }));
    vi.stubGlobal("fetch", f);
    await openRecording({ url: "./examples/a.natlas", name: "a" });
    expect(f).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({ redirect: "error" }),
    );
  });

  it("cancelOpen aborts the fetch and returns to idle", async () => {
    let signal: AbortSignal | undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_u: string, init?: RequestInit) =>
          new Promise((_res, rej) => {
            signal = init?.signal ?? undefined;
            signal?.addEventListener("abort", () =>
              rej(new DOMException("aborted", "AbortError")),
            );
          }),
      ),
    );
    const p = openRecording({ url: "./examples/a.natlas", name: "a" });
    expect(getSession().status).toBe("loading");
    cancelOpen();
    await p;
    expect(signal?.aborted).toBe(true);
    expect(getSession().status).toBe("idle");
  });
});

describe("downloadBlob", () => {
  it("attaches the anchor, clicks it, and revokes the URL late", () => {
    vi.useFakeTimers();
    try {
      URL.createObjectURL = vi.fn(() => "blob:x");
      URL.revokeObjectURL = vi.fn();
      let attached = false;
      vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
        function (this: HTMLAnchorElement) {
          attached = this.isConnected;
        },
      );
      downloadBlob(new Blob(["x"]), "a.natlas");
      expect(attached).toBe(true);
      expect(document.querySelector("a[download]")).toBeNull();
      expect(URL.revokeObjectURL).not.toHaveBeenCalled();
      vi.advanceTimersByTime(1000);
      expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:x");
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("exportRecording", () => {
  it("downloads the original bytes unchanged under the original name", async () => {
    const bytes = fixture("tiny-valid.natlas");
    await openRecording({ file: fileOf("mine.natlas", bytes) });
    let blob: Blob | undefined;
    URL.createObjectURL = vi.fn((b: Blob) => {
      blob = b;
      return "blob:x";
    });
    URL.revokeObjectURL = vi.fn();
    let download = "";
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      download = this.download;
    });
    exportRecording();
    expect(download).toBe("mine.natlas");
    const out = new Uint8Array(await blob!.arrayBuffer());
    expect(sha(out)).toBe(sha(bytes));
  });
});

describe("failSession filtering", () => {
  it("ignores aborts and errors from a provider that is not the current one", async () => {
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const old = created[0]!;
    failSession(new DOMException("closed", "AbortError"));
    expect(getSession().status).toBe("open");
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    failSession(new Error("late"), undefined, old);
    expect(getSession().status).toBe("open");
    failSession(new Error("real"), undefined, created[1]!);
    expect(getSession().status).toBe("error");
  });
});

describe("worker failure", () => {
  it("shows the background-reader error when the worker fires error", async () => {
    setProviderFactory(
      () =>
        new ArchiveTraceProvider(() => {
          const fire: Array<() => void> = [];
          return {
            port: {
              postMessage: () => queueMicrotask(() => fire.forEach((f) => f())),
              addEventListener: (
                t: string,
                l: (e: { data: unknown }) => void,
              ) => {
                if (t === "error") fire.push(() => l({ data: undefined }));
              },
            },
            terminate: () => {},
          };
        }),
    );
    await openRecording({ file: fileOf("tiny-valid.natlas") });
    const s = getSession();
    expect(s.status).toBe("error");
    if (s.status === "error")
      expect(s.message).toBe(
        "The viewer couldn't start its background reader. Reload the page and try again.",
      );
  });
});
