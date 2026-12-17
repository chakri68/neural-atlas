import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const openRecording = vi.fn(() => Promise.resolve());
vi.mock("../app/session", async (orig) => ({
  ...(await orig<typeof import("../app/session")>()),
  openRecording: (...a: unknown[]) =>
    (openRecording as (...x: unknown[]) => unknown)(...a),
}));
import type { ModelEntry, RunInfo, RunState } from "./api";
import { LabPage } from "./LabPage";

const enc = new TextEncoder();
const ev = (id: number, type: string, data: unknown) =>
  `id: ${id}\nevent: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
const jsonRes = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });

const CAPS = {
  devices: ["cpu"],
  profiles: [
    {
      id: "standard",
      label: "Standard",
      enabled: true,
      note: "All MLP layers.",
    },
    {
      id: "detailed",
      label: "Detailed",
      enabled: true,
      note: "Residual stream recording comes in a later release.",
    },
    { id: "compact", label: "Compact", enabled: false, note: "Coming later" },
  ],
  limits: { max_new_tokens: 128, max_prompt_tokens: 256 },
};
const MODELS = [
  {
    id: "local:aaa",
    label: "tiny-gemma",
    source: "local",
    architecture: "gemma3",
    family: "Gemma",
    num_layers: 2,
    size_bytes: 1000,
    usable: true,
    reason: null,
  },
  {
    id: "local:bbb",
    label: "mixtral-thing",
    source: "local",
    architecture: "mixtral",
    family: "Mixtral",
    num_layers: 4,
    size_bytes: 2000,
    usable: false,
    reason: "architecture not supported",
  },
  {
    id: "local:ccc",
    label: "broken-config",
    source: "local",
    architecture: null,
    family: null,
    num_layers: null,
    size_bytes: 0,
    usable: false,
    reason: "config.json is not a valid model config",
  },
] satisfies ModelEntry[];
const EST = {
  prompt_tokens: 18,
  max_positions: 81,
  total_bytes: 3145728,
  max_layer_bytes: 1572864,
  per_layer_bytes: [1572864, 1572864],
};

interface Ctl {
  calls: {
    path: string;
    method: string;
    body: unknown;
    headers: Record<string, string>;
  }[];
  stream: ReadableStreamDefaultController<Uint8Array> | null;
  streams: number;
  onCancel: () => void;
  eventsHandler: (() => Response) | null;
  run: RunInfo | null;
  busy: boolean;
  snapshotFails: number;
}
let ctl: Ctl;

function install() {
  ctl = {
    calls: [],
    stream: null,
    streams: 0,
    onCancel: () => {},
    eventsHandler: null,
    run: null,
    busy: false,
    snapshotFails: 0,
  };
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string, init: RequestInit = {}) => {
      const path = String(url).replace("./api/v1", "");
      const method = init.method ?? "GET";
      const body = init.body ? JSON.parse(init.body as string) : undefined;
      ctl.calls.push({
        path,
        method,
        body,
        headers: init.headers as Record<string, string>,
      });
      if (path === "/capabilities") return Promise.resolve(jsonRes(CAPS));
      if (path === "/models") return Promise.resolve(jsonRes(MODELS));
      if (path === "/runs/estimate") return Promise.resolve(jsonRes(EST));
      if (path === "/runs/r1" && method === "GET")
        return Promise.resolve(
          ctl.run
            ? jsonRes(ctl.run)
            : jsonRes({ error: "not_found", message: "No such run." }, 404),
        );
      if (path === "/runs" && method === "POST" && ctl.busy)
        return Promise.resolve(
          jsonRes(
            { error: "busy", message: "A capture is already running." },
            409,
          ),
        );
      if (path === "/runs" && method === "POST")
        return Promise.resolve(jsonRes({ id: "r1", state: "queued" }, 201));
      if (path === "/runs/r1/cancel") {
        ctl.onCancel();
        return Promise.resolve(jsonRes({}, 202));
      }
      if (path === "/runs/r1/snapshot" && ctl.snapshotFails > 0) {
        ctl.snapshotFails--;
        return Promise.resolve(
          jsonRes({ error: "not_ready", message: "not ready" }, 409),
        );
      }
      if (path === "/runs/r1/snapshot")
        return Promise.resolve(
          new Response(new Uint8Array([78, 65, 84, 76, 65, 83]), {
            headers: {
              "content-disposition":
                'attachment; filename="20260101-hello.natlas"',
            },
          }),
        );
      if (path === "/runs/r1/events") {
        ctl.streams++;
        if (ctl.eventsHandler) return Promise.resolve(ctl.eventsHandler());
        return Promise.resolve(
          new Response(
            new ReadableStream<Uint8Array>({
              start(c) {
                ctl.stream = c;
              },
            }),
          ),
        );
      }
      return Promise.resolve(jsonRes({ error: "nope", message: "nope" }, 404));
    }),
  );
}
const push = (s: string) => ctl.stream!.enqueue(enc.encode(s));

async function ready(props: { reconnectBaseMs?: number } = {}) {
  render(<LabPage {...props} />);
  await screen.findByLabelText(/tiny-gemma/);
  fireEvent.change(screen.getByLabelText("Prompt"), {
    target: { value: "Hello there" },
  });
}

beforeEach(() => {
  document.head.innerHTML = '<meta name="na-lab" content="TOK">';
  install();
  window.sessionStorage.clear();
  openRecording.mockClear();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  document.head.innerHTML = "";
});

describe("LabPage", () => {
  it("lists models, disabling unusable ones with their reason", async () => {
    render(<LabPage />);
    const bad = (await screen.findByLabelText(
      /mixtral-thing/,
    )) as HTMLInputElement;
    expect(bad.disabled).toBe(true);
    expect(screen.getByText(/architecture not supported/)).toBeTruthy();
    expect(
      (screen.getByLabelText(/tiny-gemma/) as HTMLInputElement).checked,
    ).toBe(true);
    expect(bad.checked).toBe(false);
    // An unusable model shows its label and the reason, never empty "·  ·  layers" fields.
    const broken = screen.getByLabelText(/broken-config/) as HTMLInputElement;
    expect(broken.disabled).toBe(true);
    expect(broken.closest("label")!.textContent).toBe(
      "broken-config — config.json is not a valid model config",
    );
    expect(bad.closest("label")!.textContent).toBe(
      "mixtral-thing — architecture not supported",
    );
    expect(
      screen.getByText("Runs entirely on this computer.", { exact: false }),
    ).toBeTruthy();
    expect(
      screen.getByText(
        /Recordings contain your prompt, the answer and internal activations/,
      ),
    ).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: /Compact/ }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  it("shows the live token count and estimate, debounced, with the token header", async () => {
    await ready();
    await screen.findByText(
      /18 tokens including the chat template · limit 256/,
    );
    const est = ctl.calls.filter((c) => c.path === "/runs/estimate");
    expect(est).toHaveLength(1);
    expect(est[0]!.body).toMatchObject({
      model_id: "local:aaa",
      prompt: "Hello there",
      max_new_tokens: 64,
      profile: "standard",
    });
    expect(est[0]!.headers["X-Neural-Atlas-Token"]).toBe("TOK");
    expect(screen.getByText("MLP neurons (2 layers)")).toBeTruthy();
    expect(screen.getByText("Residual stream: not recorded")).toBeTruthy();
    expect(
      screen.getByText(
        "Zoom-out tiles (built in the viewer): 0 B — built on demand",
      ),
    ).toBeTruthy();
    expect(screen.getAllByText("3.0 MiB").length).toBeGreaterThan(0);
    expect(screen.getByText("Activations, up to")).toBeTruthy();
    expect(screen.queryByText("Total, up to")).toBeNull();
    expect(
      screen.getByText("The file adds a little for tokens and statistics."),
    ).toBeTruthy();
  });

  it("starts a capture with the chosen options, streams the answer and opens the recording", async () => {
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "128" }));
    fireEvent.click(screen.getByRole("button", { name: /Detailed/ }));
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    const start = ctl.calls.find(
      (c) => c.path === "/runs" && c.method === "POST",
    )!;
    expect(start.body).toMatchObject({
      model_id: "local:aaa",
      profile: "detailed",
      max_new_tokens: 128,
      prompt: "Hello there",
    });

    push(ev(1, "phase", { state: "decoding" }));
    push(
      ev(2, "token", {
        position: 0,
        piece: "Hi",
        token_id: 1,
        phase: "prompt",
      }),
    );
    push(
      ev(3, "token", {
        position: 1,
        piece: "New",
        token_id: 2,
        phase: "generated",
      }),
    );
    push(
      ev(4, "token", {
        position: 2,
        piece: " Delhi",
        token_id: 3,
        phase: "generated",
      }),
    );
    const answer = await screen.findByLabelText("Generated answer");
    await waitFor(() => expect(answer.textContent).toBe("New␣Delhi"));
    expect(answer.getAttribute("aria-live")).toBe("polite");
    expect(screen.getByRole("status")).toBeTruthy();

    push(
      ev(5, "complete", {
        file: "x.natlas",
        size_bytes: 6,
        n_tokens: 2,
        stop_reason: "eos",
      }),
    );
    ctl.stream!.close();
    await waitFor(() => expect(openRecording).toHaveBeenCalledTimes(1));
    const arg = (openRecording.mock.calls[0] as unknown as [{ file: File }])[0];
    expect(arg.file.name).toBe("20260101-hello.natlas");
    const snap = ctl.calls.find((c) => c.path === "/runs/r1/snapshot")!;
    expect(snap.headers["X-Neural-Atlas-Token"]).toBe("TOK");
  });

  it("does not duplicate tokens across a reconnect", async () => {
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    ctl.eventsHandler = () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(
              enc.encode(
                ev(2, "token", {
                  position: 1,
                  piece: "b",
                  token_id: 2,
                  phase: "generated",
                }),
              ),
            );
            c.enqueue(enc.encode(ev(3, "complete", { file: "x.natlas" })));
            c.close();
          },
        }),
      );
    push(
      ev(1, "token", {
        position: 0,
        piece: "a",
        token_id: 1,
        phase: "generated",
      }),
    );
    ctl.stream!.error(new TypeError("drop"));
    await waitFor(() => expect(openRecording).toHaveBeenCalled());
    expect(screen.getByLabelText("Generated answer").textContent).toBe("ab");
    expect(ctl.streams).toBe(2);
  });

  it("cancel calls the endpoint and shows the cancelled message", async () => {
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    ctl.onCancel = () => {
      push(ev(1, "phase", { state: "cancelled" }));
      ctl.stream!.close();
    };
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await screen.findByText("Capture cancelled — nothing was saved.");
    expect(
      ctl.calls.some(
        (c) => c.path === "/runs/r1/cancel" && c.method === "POST",
      ),
    ).toBe(true);
    expect(openRecording).not.toHaveBeenCalled();
  });

  it("failed: shows the message and Try again", async () => {
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    push(
      ev(1, "error", {
        error: "out_of_memory",
        message: "Not enough memory for this model.",
      }),
    );
    push(ev(2, "phase", { state: "failed" }));
    ctl.stream!.close();
    await screen.findByText("Not enough memory for this model.");
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(screen.getByRole("button", { name: "Start capture" })).toBeTruthy();
  });

  it("lost connection: message and Retry resuming from the last event id", async () => {
    await ready({ reconnectBaseMs: 1 });
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    ctl.eventsHandler = () => {
      throw new TypeError("down");
    };
    push(ev(4, "phase", { state: "decoding" }));
    ctl.stream!.error(new TypeError("drop"));
    await screen.findByText(
      "Lost connection to the local runtime.",
      {},
      { timeout: 5000 },
    );
    ctl.eventsHandler = () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(enc.encode(ev(5, "complete", { file: "x.natlas" })));
            c.close();
          },
        }),
      );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(openRecording).toHaveBeenCalled());
  });

  it("download disclosure confirms before calling prepare", async () => {
    render(<LabPage />);
    await screen.findByLabelText(/tiny-gemma/);
    fireEvent.click(screen.getByText("Download a model…"));
    fireEvent.change(screen.getByLabelText("Repository id"), {
      target: { value: "google/gemma-3-270m" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Download…" }));
    expect(
      screen.getByText(
        "This downloads the model's files from Hugging Face to this computer.",
      ),
    ).toBeTruthy();
    expect(ctl.calls.some((c) => c.path === "/models/prepare")).toBe(false);
  });
});

const runInfo = (state: RunState, extra: Partial<RunInfo> = {}): RunInfo => ({
  id: "r1",
  kind: "capture",
  state,
  model_id: "local:aaa",
  request: {
    model_id: "local:aaa",
    prompt: "Back again",
    max_new_tokens: 32,
    profile: "detailed",
  },
  created_at: "2026-12-17T09:05:07+00:00",
  file: null,
  error: null,
  model_cached: true,
  last_event_id: 0,
  ...extra,
});

describe("LabPage reattach", () => {
  it("stores the run id (not the token) when a capture starts", async () => {
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    expect(window.sessionStorage.getItem("na.lab.run")).toBe("r1");
  });

  it("reattaches to a running run from event 0 and rebuilds the answer", async () => {
    window.sessionStorage.setItem("na.lab.run", "r1");
    ctl.run = runInfo("decoding");
    render(<LabPage />);
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    expect((screen.getByLabelText("Prompt") as HTMLTextAreaElement).value).toBe(
      "Back again",
    );
    expect(screen.getByRole("button", { name: "Cancel" })).toBeTruthy();
    expect(
      (
        screen.getByRole("button", { name: "32" }) as HTMLButtonElement
      ).getAttribute("aria-pressed"),
    ).toBe("true");
    push(
      ev(1, "token", {
        position: 0,
        piece: "a",
        token_id: 1,
        phase: "generated",
      }),
    );
    push(
      ev(2, "token", {
        position: 1,
        piece: "b",
        token_id: 2,
        phase: "generated",
      }),
    );
    await waitFor(() =>
      expect(screen.getByLabelText("Generated answer").textContent).toBe("ab"),
    );
    const evCall = ctl.calls.find((c) => c.path === "/runs/r1/events")!;
    expect(evCall.headers["Last-Event-ID"]).toBeUndefined();
  });

  it("completed on return offers Open recording, then clears the stored id", async () => {
    window.sessionStorage.setItem("na.lab.run", "r1");
    ctl.run = runInfo("complete", { file: "x.natlas" });
    render(<LabPage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Open recording" }),
    );
    await waitFor(() => expect(openRecording).toHaveBeenCalledTimes(1));
    expect(window.sessionStorage.getItem("na.lab.run")).toBeNull();
  });

  it("failed or cancelled on return shows that outcome", async () => {
    window.sessionStorage.setItem("na.lab.run", "r1");
    ctl.run = runInfo("failed", {
      error: { error: "disk_full", message: "Not enough disk space." },
    });
    render(<LabPage />);
    await screen.findByText("Not enough disk space.");
    cleanup();
    ctl.run = runInfo("cancelled");
    render(<LabPage />);
    await screen.findByText("Capture cancelled — nothing was saved.");
  });

  it("a stale id (404) is cleared and the form stays idle", async () => {
    window.sessionStorage.setItem("na.lab.run", "r1");
    ctl.run = null;
    render(<LabPage />);
    await waitFor(() =>
      expect(window.sessionStorage.getItem("na.lab.run")).toBeNull(),
    );
    expect(screen.getByRole("button", { name: "Start capture" })).toBeTruthy();
  });

  it("busy with no stored id says another tab is running a capture", async () => {
    ctl.busy = true;
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await screen.findByText("Another job is already running in another tab.");
  });

  it("ignores a second Start while one is starting", async () => {
    await ready();
    const b = screen.getByRole("button", { name: "Start capture" });
    fireEvent.click(b);
    fireEvent.click(b);
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    expect(
      ctl.calls.filter((c) => c.path === "/runs" && c.method === "POST"),
    ).toHaveLength(1);
  });

  it("a failed snapshot download keeps the run and offers Retry download", async () => {
    await ready();
    fireEvent.click(screen.getByRole("button", { name: "Start capture" }));
    await waitFor(() => expect(ctl.stream).not.toBeNull());
    ctl.snapshotFails = 1;
    push(ev(1, "complete", { file: "x.natlas" }));
    ctl.stream!.close();
    await screen.findByText("Couldn't download the recording.");
    expect(openRecording).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Retry download" }));
    await waitFor(() => expect(openRecording).toHaveBeenCalledTimes(1));
    expect(window.sessionStorage.getItem("na.lab.run")).toBeNull();
  });

  it("aborts the previous estimate when a newer one starts", async () => {
    await ready();
    await screen.findByText(/18 tokens including/);
    const signals: (AbortSignal | undefined)[] = [];
    const f = fetch as unknown as ReturnType<typeof vi.fn>;
    const orig = f.getMockImplementation()! as (
      u: string,
      i: RequestInit,
    ) => unknown;
    f.mockImplementation((url: string, init: RequestInit = {}) => {
      if (String(url).endsWith("/runs/estimate")) {
        signals.push(init.signal ?? undefined);
        return new Promise(() => {});
      }
      return orig(url, init);
    });
    fireEvent.click(screen.getByRole("button", { name: "Estimate only" }));
    fireEvent.click(screen.getByRole("button", { name: "Estimate only" }));
    expect(signals).toHaveLength(2);
    expect(signals[0]!.aborted).toBe(true);
    expect(signals[1]!.aborted).toBe(false);
  });
});
