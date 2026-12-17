/** Pure timing helpers for the atlas's canvas motion (texture cross-fades, view fade, selection). */
import type { Rect } from "./layout";

export const TEXTURE_FADE_MS = 120;
export const VIEW_FADE_MS = 180;
export const SELECTION_MS = 120;

/** Ease-out cubic; `t` is clamped to [0, 1]. */
export function easeOutCubic(t: number): number {
  const c = Math.min(Math.max(t, 0), 1);
  return 1 - (1 - c) ** 3;
}

/** Progress (0..1, eased) of a fade `elapsedMs` into `durationMs`; 1 when the duration is 0. */
export function fadeAlpha(elapsedMs: number, durationMs: number): number {
  if (durationMs <= 0) return 1;
  return easeOutCubic(elapsedMs / durationMs);
}

/**
 * Whether a change should cross-fade. Changes that come faster than a fade (held arrow keys,
 * fast playback) swap instantly instead, so fades never stack or lag behind the data.
 */
export function shouldCrossfade(
  sincePrevChangeMs: number,
  durationMs: number,
  reduced: boolean,
): boolean {
  return !reduced && sincePrevChangeMs >= durationMs;
}

export function lerpRect(a: Rect, b: Rect, t: number): Rect {
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    w: a.w + (b.w - a.w) * t,
    h: a.h + (b.h - a.h) * t,
  };
}
