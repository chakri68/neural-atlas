import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { MapPart, MapParts, ModelEntry } from "./api";
import { duration, MapPanel, progressText, ReviewScreen } from "./MapPanel";

const enc = new TextEncoder();
const ev = (id: number, type: string, data: unknown) =>
  `id: ${id}\nevent: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
const jsonRes = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const MODEL: ModelEntry = {
  id: "local:aaa",
  label: "tiny-gemma",
  source: "local",
  architecture: "gemma3",
  family: "Gemma",
  num_layers: 2,
  size_bytes: 1000,
  usable: true,
  reason: null,
};

const part = (id: number, extra: Partial<MapPart> = {}): MapPart => ({
  id,
  auto_name: `auto ${id}`,
  name: null,
  reviewed: false,
  size: 1000 * (id + 1),
  top_prompts: [1, 2, 3, 4].map((n) => ({
    id: `p${id}-${n}`,
    prompt: `prompt ${id}.${n}`,
    score: 1,
  })),
  top_tokens: ["a", "b"],
  ...extra,
});
const MAP_PARTS: MapParts = {
  file: "tiny.map.json",
  reviewed: false,
  parts: [part(0), part(1), part(2, { auto_name: "Quiet" })],
};

interface Ctl {
  calls: { path: string; method: string; body: unknown }[];
  stream: ReadableStreamDefaultController<Uint8Array> | null;
  busy: boolean;
  saved: unknown[];
}
let ctl: Ctl;

function install() {
  ctl = { calls: [], stream: null, busy: false, saved: [] };
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string, init: RequestInit = {}) => {
      const path = String(url).replace("./api/v1", "");
      const method = init.method ?? "GET";
      const body = init.body ? JSON.parse(init.body as string) : undefined;
      ctl.calls.push({ path, method, body });
      if (path === "/map/estimate")
        return Promise.resolve(jsonRes({ seconds: 600, bytes: 100 * 1048576 }));
      if (path === "/maps" && method === "POST")
        return Promise.resolve(
          ctl.busy
            ? jsonRes({ error: "busy", message: "busy" }, 409)
            : jsonRes({ id: "m1", state: "queued" }, 201),
        );
      if (path === "/maps")
        return Promise.resolve(
          jsonRes([
            {
              file: "tiny.map.json",
              model_id: "tiny",
              revision: null,
              parts: 3,
              reviewed: false,
            },
          ]),
        );
      if (path === "/runs/m1/events")
        return Promise.resolve(
          new Response(
            new ReadableStream<Uint8Array>({
              start(c) {
                ctl.stream = c;
              },
            }),
          ),
        );
      if (path === "/runs/m1/cancel") return Promise.resolve(jsonRes({}, 202));
      if (path === "/maps/tiny.map.json" && method === "GET")
        return Promise.resolve(jsonRes({ parts: MAP_PARTS.parts }));
      if (path === "/maps/tiny.map.json/names") {
        ctl.saved.push(body);
        const b = body as {
          names: Record<string, string>;
          approve_all: boolean;
        };
        const parts = MAP_PARTS.parts.map((p) => {
          const n = b.names[String(p.id)];
          const name = n ?? (b.approve_all ? (p.name ?? p.auto_name) : p.name);
          return {
            ...p,
            name,
            reviewed: p.reviewed || n !== undefined || b.approve_all,
          };
        });
        return Promise.resolve(
          jsonRes({
            file: "tiny.map.json",
            parts,
            reviewed: parts.every((p) => p.reviewed),
          }),
        );
      }
      return Promise.resolve(jsonRes({ error: "nope", message: "nope" }, 404));
    }),
  );
}
const push = (s: string) => ctl.stream!.enqueue(enc.encode(s));

beforeEach(() => {
  document.head.innerHTML = '<meta name="na-lab" content="TOK">';
  install();
  window.sessionStorage.clear();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  document.head.innerHTML = "";
});

describe("helpers", () => {
  it("formats progress and durations", () => {
    expect(progressText(null)).toBe("starting");
    expect(progressText({ stage: "probes", done: 37, total: 400 })).toBe(
      "probes 37/400",
    );
    expect(progressText({ stage: "clustering", k: 16 })).toBe(
      "clustering k=16",
    );
    expect(progressText({ stage: "naming" })).toBe("naming");
    expect(duration(30)).toBe("about a minute");
    expect(duration(600)).toBe("about 10 minutes");
    expect(duration(7200)).toBe("about 2.0 hours");
  });
});

describe("MapPanel", () => {
  it("shows the estimate, then progress in stage order, then the review screen", async () => {
    render(<MapPanel model={MODEL} />);
    fireEvent.click(screen.getByRole("button", { name: "Map this model" }));
    await screen.findByText(/takes about 10 minutes and up to 100 MiB/);
    expect(ctl.calls.find((c) => c.path === "/map/estimate")!.body).toEqual({
      model_id: "local:aaa",
    });
    fireEvent.click(screen.getByRole("button", { name: "Start mapping" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    expect(
      ctl.calls.find((c) => c.path === "/maps" && c.method === "POST")!.body,
    ).toEqual({ model_id: "local:aaa" });

    push(ev(1, "progress", { stage: "probes", done: 37, total: 400 }));
    await screen.findByText("probes 37/400");
    push(ev(2, "progress", { stage: "clustering", k: 16 }));
    await screen.findByText("clustering k=16");
    push(ev(3, "progress", { stage: "naming" }));
    await screen.findByText("naming");
    push(ev(4, "complete", { map: "tiny.map.json" }));
    ctl.stream!.close();

    await screen.findByLabelText("Name for part 0");
    expect(screen.getAllByRole("listitem").length).toBeGreaterThan(3);
    expect(window.sessionStorage.getItem("na.lab.map")).toBeNull();
  });

  it("cancels a running map", async () => {
    render(<MapPanel model={MODEL} />);
    fireEvent.click(screen.getByRole("button", { name: "Map this model" }));
    fireEvent.click(
      await screen.findByRole("button", { name: "Start mapping" }),
    );
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    fireEvent.click(screen.getByRole("button", { name: "Cancel mapping" }));
    await waitFor(() =>
      expect(ctl.calls.some((c) => c.path === "/runs/m1/cancel")).toBe(true),
    );
    push(ev(1, "phase", { state: "cancelled" }));
    ctl.stream!.close();
    await screen.findByText("Mapping cancelled — nothing was saved.");
  });

  it("shows a failure message from the job", async () => {
    render(<MapPanel model={MODEL} />);
    fireEvent.click(screen.getByRole("button", { name: "Map this model" }));
    fireEvent.click(
      await screen.findByRole("button", { name: "Start mapping" }),
    );
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    push(ev(1, "error", { error: "map_failed", message: "It broke." }));
    push(ev(2, "phase", { state: "failed" }));
    ctl.stream!.close();
    expect((await screen.findByRole("alert")).textContent).toBe("It broke.");
  });

  it("says so when another job is running", async () => {
    ctl.busy = true;
    render(<MapPanel model={MODEL} />);
    fireEvent.click(screen.getByRole("button", { name: "Map this model" }));
    fireEvent.click(
      await screen.findByRole("button", { name: "Start mapping" }),
    );
    expect((await screen.findByRole("alert")).textContent).toMatch(
      /Another job is already running/,
    );
  });

  it("opens a saved map for review", async () => {
    render(<MapPanel model={MODEL} />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Review tiny.map.json" }),
    );
    await screen.findByLabelText("Name for part 1");
  });

  it("disables the action without a usable model", () => {
    render(<MapPanel model={null} />);
    expect(
      (
        screen.getByRole("button", {
          name: "Map this model",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
  });
});

describe("ReviewScreen", () => {
  const renderReview = () => {
    const onSaved = vi.fn();
    render(
      <ReviewScreen map={MAP_PARTS} onSaved={onSaved} onDone={() => {}} />,
    );
    return onSaved;
  };

  it("renders one row per part with the auto name, 3 prompts, tokens and size", () => {
    renderReview();
    expect(screen.getAllByLabelText(/^Name for part/)).toHaveLength(3);
    expect(
      (screen.getByLabelText("Name for part 1") as HTMLInputElement).value,
    ).toBe("auto 1");
    expect(screen.getByText("auto: auto 0")).toBeTruthy();
    expect(screen.getByText("auto: Quiet")).toBeTruthy();
    expect(screen.getByText("prompt 0.3")).toBeTruthy();
    expect(screen.queryByText("prompt 0.4")).toBeNull();
    expect(screen.getAllByText(/"a", "b"/)).toHaveLength(3);
    expect(screen.getByText("2,000 neurons")).toBeTruthy();
  });

  it("Save sends only the edited names, then marks them reviewed", async () => {
    const onSaved = renderReview();
    const save = screen.getByRole("button", {
      name: "Save",
    }) as HTMLButtonElement;
    expect(save.disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Name for part 1"), {
      target: { value: "  Code  " },
    });
    expect(save.disabled).toBe(false);
    fireEvent.click(save);
    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
    expect(ctl.saved).toEqual([{ names: { "1": "Code" }, approve_all: false }]);
    const saved = onSaved.mock.calls[0]![0] as MapParts;
    expect(saved.parts[1]).toMatchObject({ name: "Code", reviewed: true });
    expect(saved.parts[0]).toMatchObject({ name: null, reviewed: false });
  });

  it("will not save a blank name", () => {
    renderReview();
    fireEvent.change(screen.getByLabelText("Name for part 0"), {
      target: { value: "   " },
    });
    expect(
      (screen.getByRole("button", { name: "Save" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  it("Approve all marks every part reviewed", async () => {
    const onSaved = renderReview();
    fireEvent.click(screen.getByRole("button", { name: "Approve all" }));
    await waitFor(() => expect(onSaved).toHaveBeenCalledTimes(1));
    expect(ctl.saved).toEqual([{ names: {}, approve_all: true }]);
    const saved = onSaved.mock.calls[0]![0] as MapParts;
    expect(saved.reviewed).toBe(true);
    expect(saved.parts.every((p) => p.reviewed && p.name !== null)).toBe(true);
  });

  it("shows reviewed parts as reviewed and the rest as auto", () => {
    render(
      <ReviewScreen
        map={{
          ...MAP_PARTS,
          parts: [part(0, { name: "Code", reviewed: true }), part(1)],
        }}
        onSaved={() => {}}
        onDone={() => {}}
      />,
    );
    expect(screen.getByText("reviewed")).toBeTruthy();
    expect(
      (screen.getByLabelText("Name for part 0") as HTMLInputElement).value,
    ).toBe("Code");
    expect(screen.getByText("auto: auto 1")).toBeTruthy();
  });
});
