/**
 * Lab mode is on only when the page was served by the local `neural-atlas serve`, which injects
 * `<meta name="na-lab" content="TOKEN">`. The hosted build never has it and never calls /api.
 */
const meta = (): Element | null =>
  document.querySelector('meta[name="na-lab"]');

export const labToken = (): string | null => {
  const m = meta();
  return m ? (m.getAttribute("content") ?? "") : null;
};

export const isLabMode = (): boolean => meta() !== null;
