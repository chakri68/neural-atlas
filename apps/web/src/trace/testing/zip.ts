import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { crc32 } from "node:zlib";

export interface RawEntry {
  name: string;
  data: Uint8Array;
  /** Compression method written into both headers (data stays stored). Default 0. */
  method?: number;
  /** General-purpose flag bits. Default 0. */
  flags?: number;
  /** Forge the central-directory record: raw size field and extra-field bytes. */
  forgeCentral?: { size?: number; extra?: Uint8Array };
}

const enc = new TextEncoder();

export function fixture(name: string): Uint8Array {
  return new Uint8Array(
    readFileSync(
      new URL(`../../../../../examples/fixtures/${name}`, import.meta.url),
    ),
  );
}

/** Minimal ZIP writer (STORED unless `method` says otherwise) for building hostile archives. */
export function writeZip(entries: RawEntry[]): Uint8Array {
  const parts: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  for (const e of entries) {
    const name = enc.encode(e.name);
    const crc = crc32(e.data);
    const local = new Uint8Array(30 + name.length);
    const l = new DataView(local.buffer);
    l.setUint32(0, 0x04034b50, true);
    l.setUint16(4, 20, true);
    l.setUint16(6, e.flags ?? 0, true);
    l.setUint16(8, e.method ?? 0, true);
    l.setUint32(14, crc, true);
    l.setUint32(18, e.data.length, true);
    l.setUint32(22, e.data.length, true);
    l.setUint16(26, name.length, true);
    local.set(name, 30);
    const extra = e.forgeCentral?.extra ?? new Uint8Array(0);
    const cen = new Uint8Array(46 + name.length + extra.length);
    const c = new DataView(cen.buffer);
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(4, 20, true);
    c.setUint16(6, 20, true);
    c.setUint16(8, e.flags ?? 0, true);
    c.setUint16(10, e.method ?? 0, true);
    c.setUint32(16, crc, true);
    c.setUint32(20, e.data.length, true);
    c.setUint32(24, e.forgeCentral?.size ?? e.data.length, true);
    c.setUint16(28, name.length, true);
    c.setUint16(30, extra.length, true);
    c.setUint32(42, offset, true);
    cen.set(name, 46);
    cen.set(extra, 46 + name.length);
    central.push(cen);
    parts.push(local, e.data);
    offset += local.length + e.data.length;
  }
  const cdSize = central.reduce((n, p) => n + p.length, 0);
  const eocd = new Uint8Array(22);
  const d = new DataView(eocd.buffer);
  d.setUint32(0, 0x06054b50, true);
  d.setUint16(8, entries.length, true);
  d.setUint16(10, entries.length, true);
  d.setUint32(12, cdSize, true);
  d.setUint32(16, offset, true);
  return concat([...parts, ...central, eocd]);
}

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

/** Read every entry of a (valid) archive using a plain parse of the central directory. */
export function readZip(zip: Uint8Array): RawEntry[] {
  const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
  let p = zip.length - 22;
  while (dv.getUint32(p, true) !== 0x06054b50) p--;
  const count = dv.getUint16(p + 10, true);
  let c = dv.getUint32(p + 16, true);
  const dec = new TextDecoder();
  const out: RawEntry[] = [];
  for (let i = 0; i < count; i++) {
    const size = dv.getUint32(c + 24, true);
    const nameLen = dv.getUint16(c + 28, true);
    const extra = dv.getUint16(c + 30, true);
    const comment = dv.getUint16(c + 32, true);
    const local = dv.getUint32(c + 42, true);
    const start =
      local +
      30 +
      dv.getUint16(local + 26, true) +
      dv.getUint16(local + 28, true);
    out.push({
      name: dec.decode(zip.subarray(c + 46, c + 46 + nameLen)),
      data: zip.slice(start, start + size),
    });
    c += 46 + nameLen + extra + comment;
  }
  return out;
}

export interface RewriteOptions {
  replace?: Record<string, Uint8Array>;
  drop?: string[];
  add?: RawEntry[];
  /** Rebuild checksums.json from the final entries. Default true. */
  recompute?: boolean;
}

/** Port of the Python `rewrite_archive` helper: copy a zip while changing entries. */
export function rewriteZip(
  src: Uint8Array,
  opts: RewriteOptions = {},
): Uint8Array {
  const entries = readZip(src);
  const drop = new Set(opts.drop ?? []);
  const body: RawEntry[] = entries
    .filter((e) => e.name !== "checksums.json" && !drop.has(e.name))
    .map((e) => ({ ...e, data: opts.replace?.[e.name] ?? e.data }));
  body.push(...(opts.add ?? []));
  let sums = entries.find((e) => e.name === "checksums.json")!.data;
  if (opts.recompute ?? true) {
    const map: Record<string, string> = {};
    for (const e of body)
      map[e.name] = createHash("sha256").update(e.data).digest("hex");
    sums =
      opts.replace?.["checksums.json"] ??
      enc.encode(JSON.stringify({ algorithm: "sha256", entries: map }));
  }
  return writeZip([...body, { name: "checksums.json", data: sums }]);
}

export function editJson(
  data: Uint8Array,
  fn: (obj: any) => unknown,
): Uint8Array {
  const obj = JSON.parse(new TextDecoder().decode(data));
  const result = fn(obj);
  return enc.encode(JSON.stringify(result === undefined ? obj : result));
}

/** Rewrite a safetensors header (space padded to 8 bytes), leaving the data bytes alone. */
export function editSafetensorsHeader(
  data: Uint8Array,
  fn: (h: any) => void,
): Uint8Array {
  const size = Number(
    new DataView(data.buffer, data.byteOffset).getBigUint64(0, true),
  );
  const header = JSON.parse(
    new TextDecoder().decode(data.subarray(8, 8 + size)),
  );
  fn(header);
  let raw = JSON.stringify(header);
  raw += " ".repeat((8 - (raw.length % 8)) % 8);
  const hb = enc.encode(raw);
  const out = new Uint8Array(8 + hb.length + data.length - 8 - size);
  new DataView(out.buffer).setBigUint64(0, BigInt(hb.length), true);
  out.set(hb, 8);
  out.set(data.subarray(8 + size), 8 + hb.length);
  return out;
}

export function blobOf(b: Uint8Array): Blob {
  return new Blob([b as BlobPart]);
}
