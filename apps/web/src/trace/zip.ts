import { MAX_DETAILS, invalid } from "./errors";

export interface ZipEntry {
  name: string;
  /** Offset of the local file header. */
  offset: number;
  /** Offset of the first data byte. */
  dataOffset: number;
  size: number;
  compressedSize: number;
  method: number;
  flags: number;
  crc32: number;
}

export const LIMITS = {
  maxEntries: 100_000,
  maxJson: 64 * 1024 * 1024,
  maxTotal: 4 * 1024 ** 3,
  maxHeader: 1024 * 1024,
  /** Central directory bytes we are willing to read at once. */
  maxDirectory: 64 * 1024 * 1024,
} as const;

const EOCD_SIG = 0x06054b50;
const EOCD64_SIG = 0x06064b50;
const LOCATOR64_SIG = 0x07064b50;
const CENTRAL_SIG = 0x02014b50;
const LOCAL_SIG = 0x04034b50;
const U32 = 0xffffffff;

/** Read `[start, end)` of the blob, rejecting ranges outside it. */
export async function readRange(
  blob: Blob,
  start: number,
  end: number,
): Promise<Uint8Array> {
  if (!(start >= 0 && end >= start && end <= blob.size)) {
    throw invalid(
      `read of bytes ${start}..${end} is outside the file (${blob.size} bytes)`,
    );
  }
  return new Uint8Array(await blob.slice(start, end).arrayBuffer());
}

function view(b: Uint8Array): DataView {
  return new DataView(b.buffer, b.byteOffset, b.byteLength);
}

function u64(dv: DataView, off: number): number {
  const v = dv.getBigUint64(off, true);
  if (v > BigInt(Number.MAX_SAFE_INTEGER))
    throw invalid("zip: a 64-bit field is out of range");
  return Number(v);
}

interface Directory {
  entries: number;
  size: number;
  offset: number;
}

async function findDirectory(blob: Blob): Promise<Directory> {
  const tailStart = Math.max(0, blob.size - (65536 + 22));
  const tail = await readRange(blob, tailStart, blob.size);
  const dv = view(tail);
  let pos = -1;
  for (let i = tail.length - 22; i >= 0; i--) {
    if (dv.getUint32(i, true) === EOCD_SIG) {
      pos = i;
      break;
    }
  }
  if (pos < 0)
    throw invalid("not a zip archive: no end-of-central-directory record");
  if (dv.getUint16(pos + 4, true) !== 0 || dv.getUint16(pos + 6, true) !== 0) {
    throw invalid("zip: multi-disk archives are not supported");
  }
  let entries = dv.getUint16(pos + 10, true);
  let size = dv.getUint32(pos + 12, true);
  let offset = dv.getUint32(pos + 16, true);
  if (entries === 0xffff || size === U32 || offset === U32) {
    if (pos < 20 || dv.getUint32(pos - 20, true) !== LOCATOR64_SIG) {
      throw invalid("zip: ZIP64 values without a ZIP64 locator");
    }
    const at = u64(dv, pos - 20 + 8);
    const rec = view(await readRange(blob, at, at + 56));
    if (rec.getUint32(0, true) !== EOCD64_SIG)
      throw invalid("zip: bad ZIP64 end record");
    if (rec.getUint32(16, true) !== 0 || rec.getUint32(20, true) !== 0) {
      throw invalid("zip: multi-disk archives are not supported");
    }
    entries = u64(rec, 32);
    size = u64(rec, 40);
    offset = u64(rec, 48);
  }
  return { entries, size, offset };
}

interface Central {
  entry: ZipEntry;
  nameBytes: Uint8Array;
}

function parseDirectory(buf: Uint8Array, count: number): Central[] {
  const dv = view(buf);
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const out: Central[] = [];
  let p = 0;
  for (let i = 0; i < count; i++) {
    if (p + 46 > buf.length || dv.getUint32(p, true) !== CENTRAL_SIG) {
      throw invalid("zip: corrupt central directory");
    }
    const nameLen = dv.getUint16(p + 28, true);
    const extraLen = dv.getUint16(p + 30, true);
    const commentLen = dv.getUint16(p + 32, true);
    const next = p + 46 + nameLen + extraLen + commentLen;
    if (next > buf.length) throw invalid("zip: corrupt central directory");
    let compressedSize = dv.getUint32(p + 20, true);
    let size = dv.getUint32(p + 24, true);
    let offset = dv.getUint32(p + 42, true);
    const needSize = size === U32;
    const needComp = compressedSize === U32;
    const needOff = offset === U32;
    if (needSize || needComp || needOff) {
      let q = p + 46 + nameLen;
      const end = q + extraLen;
      let found = false;
      while (q + 4 <= end) {
        const id = dv.getUint16(q, true);
        const len = dv.getUint16(q + 2, true);
        if (id === 1) {
          const fieldEnd = Math.min(q + 4 + len, end);
          let r = q + 4;
          const field = (): number => {
            if (r + 8 > fieldEnd)
              throw invalid("zip: truncated ZIP64 extra field");
            const v = u64(dv, r);
            r += 8;
            return v;
          };
          if (needSize) size = field();
          if (needComp) compressedSize = field();
          if (needOff) offset = field();
          found = true;
          break;
        }
        q += 4 + len;
      }
      if (!found) throw invalid("zip: missing ZIP64 extra field");
    }
    const nameBytes = buf.subarray(p + 46, p + 46 + nameLen);
    let name: string;
    try {
      name = decoder.decode(nameBytes);
    } catch {
      throw invalid("zip: entry name is not valid UTF-8");
    }
    out.push({
      nameBytes,
      entry: {
        name,
        offset,
        dataOffset: -1,
        size,
        compressedSize,
        method: dv.getUint16(p + 10, true),
        flags: dv.getUint16(p + 8, true),
        crc32: dv.getUint32(p + 16, true),
      },
    });
    p = next;
  }
  return out;
}

/** Name, method, encryption and size rules shared with the M3 validator. */
function safetyProblems(entries: ZipEntry[]): string[] {
  const out: string[] = [];
  const add = (m: string): void => {
    if (out.length < MAX_DETAILS) out.push(m);
  };
  const seen = new Set<string>();
  let total = 0;
  for (const e of entries) {
    const name = e.name;
    if (seen.has(name)) add(`duplicate entry name: ${JSON.stringify(name)}`);
    seen.add(name);
    if (
      name.startsWith("/") ||
      name.includes("\\") ||
      name.split("/").includes("..")
    ) {
      add(`unsafe path: ${JSON.stringify(name)}`);
    }
    if (e.flags & 0x1 || e.flags & 0x40)
      add(`encrypted entry: ${JSON.stringify(name)}`);
    if (e.method !== 0) {
      add(
        `${JSON.stringify(name)}: compression method ${e.method} is not allowed (STORE only)`,
      );
    } else if (e.compressedSize !== e.size) {
      add(
        `${JSON.stringify(name)}: stored size ${e.compressedSize} differs from size ${e.size}`,
      );
    }
    if (name.endsWith(".json") && e.size > LIMITS.maxJson) {
      add(
        `${JSON.stringify(name)}: JSON entry is ${e.size} bytes, over ${LIMITS.maxJson}`,
      );
    }
    total += e.size;
  }
  if (total > LIMITS.maxTotal)
    add(`total declared size ${total} exceeds ${LIMITS.maxTotal}`);
  return out;
}

/**
 * Read the central directory with bounded reads and enforce the archive safety limits.
 * Throws `NatlasError("invalid")` for anything malformed or hostile.
 */
export async function readCentralDirectory(blob: Blob): Promise<ZipEntry[]> {
  const dir = await findDirectory(blob);
  if (dir.entries > LIMITS.maxEntries) {
    throw invalid(`too many entries: ${dir.entries} > ${LIMITS.maxEntries}`);
  }
  if (dir.size > LIMITS.maxDirectory)
    throw invalid("zip: central directory is too large");
  if (dir.entries * 46 > dir.size)
    throw invalid("zip: central directory is too small");
  const central = parseDirectory(
    await readRange(blob, dir.offset, dir.offset + dir.size),
    dir.entries,
  );
  const problems = safetyProblems(central.map((c) => c.entry));
  if (problems.length) throw invalid(...problems);

  for (let i = 0; i < central.length; i += 256) {
    await Promise.all(
      central.slice(i, i + 256).map(async ({ entry, nameBytes }) => {
        const head = await readRange(
          blob,
          entry.offset,
          entry.offset + 30 + nameBytes.length,
        );
        const dv = view(head);
        if (dv.getUint32(0, true) !== LOCAL_SIG) {
          throw invalid(`${JSON.stringify(entry.name)}: bad local header`);
        }
        const nameLen = dv.getUint16(26, true);
        const same =
          nameLen === nameBytes.length &&
          nameBytes.every((b, k) => head[30 + k] === b);
        if (!same)
          throw invalid(
            `${JSON.stringify(entry.name)}: local header name mismatch`,
          );
        entry.dataOffset = entry.offset + 30 + nameLen + dv.getUint16(28, true);
        if (entry.dataOffset + entry.compressedSize > blob.size) {
          throw invalid(
            `${JSON.stringify(entry.name)}: data runs past the end of the file`,
          );
        }
      }),
    );
  }
  return central.map((c) => c.entry);
}
