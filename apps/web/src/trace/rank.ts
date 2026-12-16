/**
 * 1-based rank of `row[unit]` by |x| descending among finite values, and the
 * count of finite values. Ties share the best rank. A non-finite value has
 * rank 0 (unranked).
 */
export function rankOf(
  row: Float32Array,
  unit: number,
): { rank: number; of: number } {
  const x = row[unit];
  if (x === undefined) throw new RangeError(`unit ${unit} out of range`);
  let of = 0;
  let greater = 0;
  const a = Math.abs(x);
  const finite = Number.isFinite(x);
  for (let i = 0; i < row.length; i++) {
    const v = row[i]!;
    if (!Number.isFinite(v)) continue;
    of++;
    if (finite && Math.abs(v) > a) greater++;
  }
  return { rank: finite ? greater + 1 : 0, of };
}
