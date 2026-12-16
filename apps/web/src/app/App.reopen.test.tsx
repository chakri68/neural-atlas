import { Blob as NodeBlob, File as NodeFile } from "node:buffer";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("../atlas/AtlasCanvas", () => ({
  AtlasCanvas: () => <div data-testid="canvas" />,
}));

import { createHandlers } from "../trace/handlers";
import { ArchiveTraceProvider } from "../trace/provider";
import { serve } from "../trace/rpc";
import { App } from "./App";
import {
  closeSession,
  getSession,
  openRecording,
  setProviderFactory,
} from "./session";

void NodeBlob;
const bytes = new Uint8Array(
  readFileSync(
    resolve(process.cwd(), "../../examples/fixtures/tiny-valid.natlas"),
  ),
);
const fileOf = () =>
  new NodeFile(
    [bytes as unknown as ArrayBuffer],
    "tiny-valid.natlas",
  ) as unknown as File;

let verifyFirstInstantly = false;
let made = 0;
beforeEach(() => {
  verifyFirstInstantly = false;
  made = 0;
  // Verification never finishes (except optionally for the first provider), so a second open can
  // start while the status bar still says "Verifying".
  setProviderFactory(
    () =>
      new ArchiveTraceProvider(() => {
        const { port1, port2 } = new MessageChannel();
        const instant = verifyFirstInstantly && made++ === 0;
        const handlers = createHandlers();
        if (!instant) handlers.verifyAll = () => new Promise(() => {});
        serve(port2, handlers);
        return {
          port: port1,
          terminate: () => {
            port1.close();
            port2.close();
          },
        };
      }),
  );
  window.location.hash = "#/";
});
afterEach(() => {
  cleanup();
  closeSession();
  window.location.hash = "";
});

describe("re-opening while verification is running", () => {
  it("does not show an error and the second open succeeds", async () => {
    render(<App />);
    await openRecording({ file: fileOf() });
    await waitFor(() => expect(screen.getByText(/Verifying/)).toBeTruthy());
    const first = getSession();
    await openRecording({ file: fileOf() });
    await waitFor(() => expect(screen.getByText(/Verifying/)).toBeTruthy());
    const s = getSession();
    expect(s.status).toBe("open");
    if (s.status === "open" && first.status === "open")
      expect(s.provider).not.toBe(first.provider);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByText(/isn't a valid Neural Atlas/)).toBeNull();
  });

  it("re-opening the same recording resets the Verified state", async () => {
    verifyFirstInstantly = true;
    render(<App />);
    await openRecording({ file: fileOf() });
    await waitFor(() => expect(screen.getByText("Verified")).toBeTruthy());
    await openRecording({ file: fileOf() });
    await waitFor(() => expect(screen.getByText(/Verifying/)).toBeTruthy());
    expect(screen.queryByText("Verified")).toBeNull();
  });
});
