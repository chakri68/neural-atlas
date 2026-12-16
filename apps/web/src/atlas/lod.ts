/** Level-of-detail choice for the units view: 3 px rule with +/-20% hysteresis. Pure. */

/** A (pooled) cell must project to at least this many screen pixels. */
export const MIN_CELL_PX = 3;
export const HYSTERESIS = 0.2;
/** The worker accepts levels 0..7. */
export const MAX_LEVEL = 7;

/** Smallest level k whose pooled cell (2^k cells) projects to >= 3 px. */
export function idealLevel(cellPx: number, maxLevel = MAX_LEVEL): number {
  let k = 0;
  while (k < maxLevel && cellPx * 2 ** k < MIN_CELL_PX) k++;
  return k;
}

/**
 * Level for a projected full-resolution cell size of `cellPx`, given the level now shown.
 * Coarsen only when the current pooled cell drops below 3 px - 20%; refine only when the
 * finer cell would reach 3 px + 20%. Between the two the current level stays.
 */
export function chooseLevel(
  cellPx: number,
  current: number,
  maxLevel = MAX_LEVEL,
): number {
  let k = Math.min(Math.max(0, current), maxLevel);
  const low = MIN_CELL_PX * (1 - HYSTERESIS);
  const high = MIN_CELL_PX * (1 + HYSTERESIS);
  while (k < maxLevel && cellPx * 2 ** k < low) k++;
  while (k > 0 && cellPx * 2 ** (k - 1) >= high) k--;
  return k;
}
