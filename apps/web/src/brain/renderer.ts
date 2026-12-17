/**
 * Dependency-free WebGL2 point renderer for the brain view.
 *
 * One gl.POINTS draw for every neuron. Positions live in two static buffers
 * (`from` and `to`) mixed by a uniform `t` for easing; colours live in one
 * RGBA8 texture 2048 texels wide, where point i reads texel i via
 * gl_VertexID. Blending is premultiplied alpha with depth testing off: the
 * points are small and mostly opaque, so sort-free blending reads fine.
 * Shaders are inline strings (no eval), so the CSP is unchanged.
 */

import { viewProj, type OrbitCamera } from "./camera";

export const TEX_WIDTH = 2048;

/** Texel coordinates of point i in the colour texture. */
export function packIndex(i: number): [number, number] {
  return [i % TEX_WIDTH, Math.floor(i / TEX_WIDTH)];
}

/** Unrecorded-layer grey, #3a3530 at alpha 0.5 (straight alpha). */
export const GREY_RGBA: readonly [number, number, number, number] = [
  0x3a, 0x35, 0x30, 128,
];

/**
 * Point size factor: size = clamp(POINT_K / clip w, 1.5, 6) CSS px × dpr.
 * The [1.5, 6] clamp is a recorded ruling (M7 Task 2 review); keep it.
 */
const POINT_K = 9;
const SELECTED_RGB = [1, 0xb0 / 255, 0] as const; // #ffb000
const HOVERED_RGB = [0.94, 0.91, 0.86] as const;

/** The renderer's public surface; Task 4 fakes this in its tests. */
export interface BrainRendererLike {
  setPositions(
    positions: Float32Array,
    from?: Float32Array,
    easeMs?: number,
  ): void;
  setColours(layerOffset: number, rgba: Uint8ClampedArray): void;
  setGrey(layerOffset: number, count: number): void;
  setHighlight(selected: number, hovered: number): void;
  render(cam: OrbitCamera, now: number): boolean;
  /** Most points the renderer can draw, if known. */
  readonly maxPoints?: number;
  resize(w: number, h: number, dpr: number): void;
  destroy(): void;
}

const POINT_VS = `#version 300 es
layout(location = 0) in vec3 a_to;
layout(location = 1) in vec3 a_from;
uniform mat4 u_viewProj;
uniform float u_t;
uniform float u_k;
uniform float u_dpr;
uniform highp sampler2D u_tex;
out vec4 v_colour;
void main() {
  vec3 p = mix(a_from, a_to, u_t);
  gl_Position = u_viewProj * vec4(p, 1.0);
  gl_PointSize = clamp(u_k / max(gl_Position.w, 1e-3), 1.5, 6.0) * u_dpr;
  v_colour = texelFetch(u_tex, ivec2(gl_VertexID % ${TEX_WIDTH}, gl_VertexID / ${TEX_WIDTH}), 0);
}
`;

const POINT_FS = `#version 300 es
precision mediump float;
in vec4 v_colour;
out vec4 o_colour;
void main() {
  if (length(gl_PointCoord - 0.5) > 0.5) discard;
  o_colour = vec4(v_colour.rgb * v_colour.a, v_colour.a);
}
`;

// Ring vertices: to (3), from (3), thickness in CSS px (1), rgb (3).
const RING_VS = `#version 300 es
layout(location = 0) in vec3 a_to;
layout(location = 1) in vec3 a_from;
layout(location = 2) in float a_thick;
layout(location = 3) in vec3 a_rgb;
uniform mat4 u_viewProj;
uniform float u_t;
uniform float u_k;
uniform float u_dpr;
out float v_size;
out float v_thick;
out vec3 v_rgb;
void main() {
  vec3 p = mix(a_from, a_to, u_t);
  gl_Position = u_viewProj * vec4(p, 1.0);
  float core = clamp(u_k / max(gl_Position.w, 1e-3), 1.5, 6.0);
  // Core, a 1px gap, then the ring, on both sides.
  v_size = (core + 2.0 * (1.0 + a_thick)) * u_dpr;
  v_thick = a_thick * u_dpr;
  v_rgb = a_rgb;
  gl_PointSize = v_size;
}
`;

const RING_FS = `#version 300 es
precision mediump float;
in float v_size;
in float v_thick;
in vec3 v_rgb;
out vec4 o_colour;
void main() {
  float r = length(gl_PointCoord - 0.5) * v_size;
  float outer = v_size * 0.5;
  if (r > outer || r < outer - v_thick) discard;
  o_colour = vec4(v_rgb, 1.0);
}
`;

const RING_STRIDE = 10;

function compile(
  gl: WebGL2RenderingContext,
  type: number,
  src: string,
): WebGLShader {
  const s = gl.createShader(type);
  if (!s) throw new Error("webgl2");
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
    const log = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`brain shader: ${log ?? "compile failed"}`);
  }
  return s;
}

function link(
  gl: WebGL2RenderingContext,
  vs: string,
  fs: string,
): WebGLProgram {
  const v = compile(gl, gl.VERTEX_SHADER, vs);
  const f = compile(gl, gl.FRAGMENT_SHADER, fs);
  const p = gl.createProgram();
  if (!p) throw new Error("webgl2");
  gl.attachShader(p, v);
  gl.attachShader(p, f);
  gl.linkProgram(p);
  gl.deleteShader(v);
  gl.deleteShader(f);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) {
    const log = gl.getProgramInfoLog(p);
    gl.deleteProgram(p);
    throw new Error(`brain program: ${log ?? "link failed"}`);
  }
  return p;
}

interface Uniforms {
  viewProj: WebGLUniformLocation | null;
  t: WebGLUniformLocation | null;
  k: WebGLUniformLocation | null;
  dpr: WebGLUniformLocation | null;
}

function uniforms(gl: WebGL2RenderingContext, p: WebGLProgram): Uniforms {
  return {
    viewProj: gl.getUniformLocation(p, "u_viewProj"),
    t: gl.getUniformLocation(p, "u_t"),
    k: gl.getUniformLocation(p, "u_k"),
    dpr: gl.getUniformLocation(p, "u_dpr"),
  };
}

export class BrainRenderer implements BrainRendererLike {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly pointProgram: WebGLProgram;
  private readonly ringProgram: WebGLProgram;
  private readonly pointU: Uniforms;
  private readonly ringU: Uniforms;
  private readonly texLoc: WebGLUniformLocation | null;
  private readonly pointVao: WebGLVertexArrayObject;
  private readonly ringVao: WebGLVertexArrayObject;
  private readonly toBuf: WebGLBuffer;
  private readonly fromBuf: WebGLBuffer;
  private readonly ringBuf: WebGLBuffer;
  private readonly tex: WebGLTexture;

  private count = 0;
  private texRows = 0;
  private to: Float32Array = new Float32Array(0);
  private from: Float32Array = new Float32Array(0);
  private easeMs = 0;
  private easeStart: number | null = null;
  private easing = false;
  private selected = -1;
  private hovered = -1;
  private ringCount = 0;
  private ringDirty = false;
  private readonly ringData = new Float32Array(2 * RING_STRIDE);
  private width = 1;
  private height = 1;
  private dpr = 1;
  private grey = new Uint8ClampedArray(0);
  private destroyed = false;

  constructor(canvas: HTMLCanvasElement) {
    let gl: WebGL2RenderingContext | null = null;
    try {
      gl = canvas.getContext("webgl2", {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
      });
    } catch {
      gl = null;
    }
    if (!gl) throw new Error("webgl2");
    this.canvas = canvas;
    this.gl = gl;

    this.pointProgram = link(gl, POINT_VS, POINT_FS);
    this.ringProgram = link(gl, RING_VS, RING_FS);
    this.pointU = uniforms(gl, this.pointProgram);
    this.ringU = uniforms(gl, this.ringProgram);
    this.texLoc = gl.getUniformLocation(this.pointProgram, "u_tex");

    const make = <T>(x: T | null): T => {
      if (x === null) throw new Error("webgl2");
      return x;
    };
    this.toBuf = make(gl.createBuffer());
    this.fromBuf = make(gl.createBuffer());
    this.ringBuf = make(gl.createBuffer());
    this.tex = make(gl.createTexture());
    this.pointVao = make(gl.createVertexArray());
    this.ringVao = make(gl.createVertexArray());

    gl.bindVertexArray(this.pointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.toBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.fromBuf);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(this.ringVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ringBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.ringData.byteLength, gl.DYNAMIC_DRAW);
    const stride = RING_STRIDE * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 28);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 0);
  }

  /**
   * Sets point positions (3 floats per point, in point order). With `from`
   * of the same length and `easeMs` > 0, points ease from `from` to
   * `positions` over `easeMs` (ease-out cubic), starting at the next render.
   * A new point count reallocates the colour texture, filled with grey.
   */
  setPositions(positions: Float32Array, from?: Float32Array, easeMs = 0): void {
    if (this.destroyed) return;
    const gl = this.gl;
    const count = (positions.length / 3) | 0;
    const ease =
      from !== undefined && from.length === positions.length && easeMs > 0;
    this.to = positions;
    this.from = ease ? from : positions;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.toBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.fromBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.from, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.easing = ease;
    this.easeMs = ease ? easeMs : 0;
    this.easeStart = null;

    if (count !== this.count) {
      this.count = count;
      this.allocateTexture();
    }
    this.ringDirty = true;
  }

  private allocateTexture(): void {
    const gl = this.gl;
    const rows = Math.max(1, Math.ceil(this.count / TEX_WIDTH));
    this.texRows = rows;
    const data = new Uint8Array(TEX_WIDTH * rows * 4);
    for (let i = 0; i < data.length; i += 4) {
      data[i] = GREY_RGBA[0];
      data[i + 1] = GREY_RGBA[1];
      data[i + 2] = GREY_RGBA[2];
      data[i + 3] = GREY_RGBA[3];
    }
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA8,
      TEX_WIDTH,
      rows,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      data,
    );
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /**
   * Writes straight-alpha RGBA for consecutive points starting at point
   * index `layerOffset`. Texels past the point count are dropped.
   */
  setColours(layerOffset: number, rgba: Uint8ClampedArray): void {
    if (this.destroyed || layerOffset < 0) return;
    const n = Math.min((rgba.length / 4) | 0, this.count - layerOffset);
    if (n <= 0) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    let i = layerOffset;
    let src = 0;
    const end = layerOffset + n;
    const upload = (x: number, y: number, w: number, h: number) => {
      const len = w * h * 4;
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        x,
        y,
        w,
        h,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        rgba.subarray(src, src + len),
      );
      src += len;
      i += w * h;
    };
    // Partial leading row.
    const [x0, y0] = packIndex(i);
    if (x0 !== 0) upload(x0, y0, Math.min(TEX_WIDTH - x0, end - i), 1);
    // Full middle rows in one call.
    const full = Math.floor((end - i) / TEX_WIDTH);
    if (full > 0) upload(0, packIndex(i)[1], TEX_WIDTH, full);
    // Partial trailing row.
    if (end > i) upload(0, packIndex(i)[1], end - i, 1);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  /** Marks `count` points from `layerOffset` as unrecorded (dim grey). */
  setGrey(layerOffset: number, count: number): void {
    if (count <= 0) return;
    if (this.grey.length < count * 4) {
      this.grey = new Uint8ClampedArray(count * 4);
      for (let i = 0; i < this.grey.length; i += 4) {
        this.grey[i] = GREY_RGBA[0];
        this.grey[i + 1] = GREY_RGBA[1];
        this.grey[i + 2] = GREY_RGBA[2];
        this.grey[i + 3] = GREY_RGBA[3];
      }
    }
    this.setColours(layerOffset, this.grey.subarray(0, count * 4));
  }

  /** Point indices to ring (−1 for none). */
  setHighlight(selected: number, hovered: number): void {
    if (selected === this.selected && hovered === this.hovered) return;
    this.selected = selected;
    this.hovered = hovered;
    this.ringDirty = true;
  }

  private updateRings(): void {
    this.ringDirty = false;
    const d = this.ringData;
    let n = 0;
    const put = (i: number, thick: number, rgb: readonly number[]) => {
      if (i < 0 || i >= this.count) return;
      const o = n * RING_STRIDE;
      for (let k = 0; k < 3; k++) {
        d[o + k] = this.to[i * 3 + k]!;
        d[o + 3 + k] = this.from[i * 3 + k]!;
        d[o + 7 + k] = rgb[k]!;
      }
      d[o + 6] = thick;
      n++;
    };
    // Hovered first so the selected ring draws on top.
    if (this.hovered !== this.selected) put(this.hovered, 1, HOVERED_RGB);
    put(this.selected, 2, SELECTED_RGB);
    this.ringCount = n;
    if (n > 0) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ringBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, d.subarray(0, n * RING_STRIDE));
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
    }
  }

  /** Draws a frame. Returns true while a position ease is still running. */
  render(cam: OrbitCamera, now: number): boolean {
    if (this.destroyed) return false;
    const gl = this.gl;
    let t = 1;
    if (this.easing) {
      if (this.easeStart === null) this.easeStart = now;
      const f = Math.min(1, Math.max(0, (now - this.easeStart) / this.easeMs));
      if (f >= 1) this.easing = false;
      else t = 1 - (1 - f) ** 3;
    }
    if (this.ringDirty) this.updateRings();

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (this.count === 0) return this.easing;
    const m = viewProj(cam, this.width / this.height);

    gl.useProgram(this.pointProgram);
    gl.uniformMatrix4fv(this.pointU.viewProj, false, m);
    gl.uniform1f(this.pointU.t, t);
    gl.uniform1f(this.pointU.k, POINT_K);
    gl.uniform1f(this.pointU.dpr, this.dpr);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.uniform1i(this.texLoc, 0);
    gl.bindVertexArray(this.pointVao);
    gl.drawArrays(gl.POINTS, 0, this.count);

    if (this.ringCount > 0) {
      gl.useProgram(this.ringProgram);
      gl.uniformMatrix4fv(this.ringU.viewProj, false, m);
      gl.uniform1f(this.ringU.t, t);
      gl.uniform1f(this.ringU.k, POINT_K);
      gl.uniform1f(this.ringU.dpr, this.dpr);
      gl.bindVertexArray(this.ringVao);
      gl.drawArrays(gl.POINTS, 0, this.ringCount);
    }
    gl.bindVertexArray(null);
    return this.easing;
  }

  /** Sizes the drawing buffer to `w`×`h` CSS px at `dpr`. */
  resize(w: number, h: number, dpr: number): void {
    this.width = Math.max(1, w);
    this.height = Math.max(1, h);
    this.dpr = dpr > 0 ? dpr : 1;
    this.canvas.width = Math.max(1, Math.round(this.width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(this.height * this.dpr));
  }

  /** Most points the colour texture can hold: TEX_WIDTH × MAX_TEXTURE_SIZE rows. */
  get maxPoints(): number {
    const rows = this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE) as number;
    return TEX_WIDTH * (rows > 0 ? rows : 2048);
  }

  /** Point count and texture rows, for debugging and tests. */
  get stats(): { points: number; texRows: number } {
    return { points: this.count, texRows: this.texRows };
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    const gl = this.gl;
    gl.deleteBuffer(this.toBuf);
    gl.deleteBuffer(this.fromBuf);
    gl.deleteBuffer(this.ringBuf);
    gl.deleteTexture(this.tex);
    gl.deleteVertexArray(this.pointVao);
    gl.deleteVertexArray(this.ringVao);
    gl.deleteProgram(this.pointProgram);
    gl.deleteProgram(this.ringProgram);
    this.to = new Float32Array(0);
    this.from = new Float32Array(0);
    this.grey = new Uint8ClampedArray(0);
  }
}
