import { decodeFloat16 } from "./float16";
import { invalid } from "./errors";
import { LIMITS } from "./zip";

export type ReadRange = (start: number, end: number) => Promise<Uint8Array>;

export interface TensorDesc {
  dtype?: unknown;
  shape?: unknown;
  data_offsets?: unknown;
}

export type SafetensorsHeader = Record<string, TensorDesc | unknown>;

export type HeaderResult =
  | { ok: true; header: SafetensorsHeader; dataLen: number; dataStart: number }
  | { ok: false; problem: string };

/** Bounded header parse: 8 length bytes plus at most 1 MiB of JSON. `size` is the entry size. */
export async function parseHeader(
  read: ReadRange,
  size: number,
): Promise<HeaderResult> {
  if (size < 8)
    return { ok: false, problem: "header truncated (no length prefix)" };
  const head = await read(0, 8);
  const hlen = new DataView(head.buffer, head.byteOffset, 8).getBigUint64(
    0,
    true,
  );
  if (hlen > BigInt(LIMITS.maxHeader) || hlen > BigInt(size - 8)) {
    return {
      ok: false,
      problem: `header length ${hlen} is too large for the entry`,
    };
  }
  const n = Number(hlen);
  let header: unknown;
  try {
    header = JSON.parse(new TextDecoder().decode(await read(8, 8 + n)));
  } catch {
    return { ok: false, problem: "header is not valid JSON" };
  }
  if (typeof header !== "object" || header === null || Array.isArray(header)) {
    return { ok: false, problem: "header is not an object" };
  }
  return {
    ok: true,
    header: header as SafetensorsHeader,
    dataLen: size - 8 - n,
    dataStart: 8 + n,
  };
}

export const DTYPES: Record<string, { name: string; bytes: number }> = {
  float16: { name: "F16", bytes: 2 },
  bfloat16: { name: "BF16", bytes: 2 },
  float32: { name: "F32", bytes: 4 },
  float64: { name: "F64", bytes: 8 },
};

/** Decode the named tensor of a whole (already verified) safetensors entry to float32. */
export function decodeTensor(
  bytes: Uint8Array,
  tensor: string,
  dtype: string,
): Float32Array {
  const hlen = Number(
    new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true),
  );
  if (hlen > LIMITS.maxHeader || hlen > bytes.length - 8)
    throw invalid("bad safetensors header");
  const header = JSON.parse(
    new TextDecoder().decode(bytes.subarray(8, 8 + hlen)),
  ) as Record<string, TensorDesc>;
  const offsets = header[tensor]?.data_offsets;
  if (!Array.isArray(offsets) || offsets.length !== 2)
    throw invalid("bad tensor offsets");
  const [a, b] = offsets as [number, number];
  const start = 8 + hlen + a;
  const raw = bytes.subarray(start, 8 + hlen + b);
  if (raw.length !== b - a) throw invalid("tensor data runs past the entry");
  if (dtype === "float16") return decodeFloat16(raw);
  if (dtype === "float32") {
    if (raw.length % 4) throw invalid("float32 tensor has a ragged length");
    const copy = new Uint8Array(raw); // realigns to a fresh buffer
    return new Float32Array(copy.buffer, 0, raw.length / 4);
  }
  throw invalid(`unsupported dtype ${dtype}`);
}
