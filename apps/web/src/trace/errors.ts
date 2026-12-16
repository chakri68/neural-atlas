export type NatlasErrorCode = "invalid" | "version" | "damaged" | "worker";

export const WORKER_FAILED =
  "The viewer couldn't start its background reader. Reload the page and try again.";

export const OPEN_TIMED_OUT =
  "This recording took too long to open. Try again, or try a smaller file.";

export const MAX_DETAILS = 20;

export interface NatlasErrorInit {
  entry?: string;
  details?: string[];
  /** Major format version, for `code: "version"`. */
  formatVersion?: string;
  /** For `code: "worker"`: the open call timed out (the worker itself did not fail). */
  timedOut?: boolean;
}

/** Structured reader failure. `userMessage` is the exact text shown on the error screen. */
export class NatlasError extends Error {
  readonly code: NatlasErrorCode;
  readonly entry: string | undefined;
  readonly details: string[];
  readonly formatVersion: string | undefined;

  constructor(code: NatlasErrorCode, init: NatlasErrorInit = {}) {
    super(NatlasError.messageFor(code, init));
    this.name = "NatlasError";
    this.code = code;
    this.entry = init.entry;
    this.details = (init.details ?? []).slice(0, MAX_DETAILS);
    this.formatVersion = init.formatVersion;
  }

  get userMessage(): string {
    return this.message;
  }

  private static messageFor(
    code: NatlasErrorCode,
    init: NatlasErrorInit,
  ): string {
    if (code === "version") {
      return `This recording was made by a newer version of Neural Atlas (format ${init.formatVersion ?? "?"}). Update the viewer to open it.`;
    }
    if (code === "worker")
      return init.timedOut ? OPEN_TIMED_OUT : WORKER_FAILED;
    if (code === "damaged") {
      return `This recording is damaged: ${init.entry ?? "an entry"} doesn't match its checksum.`;
    }
    return "This file isn't a valid Neural Atlas recording.";
  }
}

export function invalid(...details: string[]): NatlasError {
  return new NatlasError("invalid", { details });
}
