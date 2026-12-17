/**
 * Orbit camera around the origin. Right-handed, y up; yaw turns about y and
 * pitch tilts toward +y. `distance` is measured from the origin.
 */

import { BOUND_RADIUS } from "./geometry";

export interface OrbitCamera {
  yaw: number;
  pitch: number;
  distance: number;
}

export const FOV_Y = Math.PI / 4;
/** Near clip distance; points at or closer are clipped (and not pickable). */
export const NEAR = 0.05;
const FAR = 100;
const PITCH_LIMIT = 1.4;
const MIN_DISTANCE = 1.2;
const MAX_DISTANCE = 12;
const FOCUS_DISTANCE = 2.2;
const FIT_MARGIN = 1.1;

const clamp = (x: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, x));

export function defaultCamera(): OrbitCamera {
  // Fit the brain's bounding sphere inside the vertical field of view.
  const radius = BOUND_RADIUS * FIT_MARGIN;
  const distance = clamp(
    radius / Math.sin(FOV_Y / 2),
    MIN_DISTANCE,
    MAX_DISTANCE,
  );
  // A three-quarter view from the left, slightly behind and above: front
  // (block 0) on the left, cerebellum under the back on the right.
  return { yaw: -1.3, pitch: 0.35, distance };
}

export const fit = defaultCamera;

export function orbit(cam: OrbitCamera, dx: number, dy: number): OrbitCamera {
  return {
    yaw: cam.yaw + dx,
    pitch: clamp(cam.pitch + dy, -PITCH_LIMIT, PITCH_LIMIT),
    distance: cam.distance,
  };
}

export function zoom(cam: OrbitCamera, factor: number): OrbitCamera {
  return {
    ...cam,
    distance: clamp(cam.distance * factor, MIN_DISTANCE, MAX_DISTANCE),
  };
}

/** Turns the camera so it looks at `p` along the ray from the origin. */
export function focusOn(
  cam: OrbitCamera,
  p: [number, number, number],
): OrbitCamera {
  const [x, y, z] = p;
  const flat = Math.hypot(x, z);
  if (flat < 1e-9 && Math.abs(y) < 1e-9) {
    return { ...cam, distance: FOCUS_DISTANCE };
  }
  return {
    yaw: flat < 1e-9 ? cam.yaw : Math.atan2(x, z),
    pitch: clamp(Math.atan2(y, flat), -PITCH_LIMIT, PITCH_LIMIT),
    distance: FOCUS_DISTANCE,
  };
}

/** Camera position in world space. */
export function eye(cam: OrbitCamera): [number, number, number] {
  const cp = Math.cos(cam.pitch);
  return [
    cam.distance * cp * Math.sin(cam.yaw),
    cam.distance * Math.sin(cam.pitch),
    cam.distance * cp * Math.cos(cam.yaw),
  ];
}

/** Column-major projection × view matrix for the camera. */
export function viewProj(cam: OrbitCamera, aspect: number): Float32Array {
  const [ex, ey, ez] = eye(cam);
  // Forward f points from the eye to the origin.
  const d = Math.hypot(ex, ey, ez);
  const fx = -ex / d;
  const fy = -ey / d;
  const fz = -ez / d;
  // s = f × up(0,1,0), normalised
  let sx = -fz;
  let sz = fx;
  const sl = Math.hypot(sx, sz) || 1;
  sx /= sl;
  sz /= sl;
  const sy = 0;
  // u = s × f
  const ux = sy * fz - sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy - sy * fx;
  // View matrix rows: s, u, −f, translated by −eye.
  const tx = -(sx * ex + sy * ey + sz * ez);
  const ty = -(ux * ex + uy * ey + uz * ez);
  const tz = fx * ex + fy * ey + fz * ez;

  const t = 1 / Math.tan(FOV_Y / 2);
  const a = t / (aspect > 0 ? aspect : 1);
  const c = (FAR + NEAR) / (NEAR - FAR);
  const e = (2 * FAR * NEAR) / (NEAR - FAR);

  // P × V with P = [[a,0,0,0],[0,t,0,0],[0,0,c,e],[0,0,-1,0]], column-major.
  const m = new Float32Array(16);
  m[0] = a * sx;
  m[1] = t * ux;
  m[2] = c * -fx;
  m[3] = fx;
  m[4] = a * sy;
  m[5] = t * uy;
  m[6] = c * -fy;
  m[7] = fy;
  m[8] = a * sz;
  m[9] = t * uz;
  m[10] = c * -fz;
  m[11] = fz;
  m[12] = a * tx;
  m[13] = t * ty;
  m[14] = c * tz + e;
  m[15] = -tz;
  return m;
}
