import { useState } from "react";
import { mapCaption } from "../brain/parts";
import type { View } from "./store";
import { VIEW_LABELS } from "./ViewSwitcher";

export const CAPTIONS: Record<View, string> = {
  brain:
    "Illustrative shape. Each dot is a neuron; dots close together behaved alike in this recording. Brightness is the value at the selected token. Drag to turn, scroll to zoom.",
  overview:
    "One row per block, one column per token. Brightness summarises each block at each token.",
  units:
    "Every neuron in each block at the selected token. Position in the grid is just index order.",
};
export const HINTS: Record<View, string> = {
  brain: "Try: press play and watch the cloud light up, then click a dot.",
  overview: "Try: click a bright cell to jump to that block and token.",
  units: "Try: hover a cell, then use Go to peak in the inspector.",
};

const hintKey = (v: View) => `na.hint.${v}`;
function seen(v: View): boolean {
  try {
    return window.localStorage.getItem(hintKey(v)) !== null;
  } catch {
    return false;
  }
}

export function ViewCaption({
  view,
  probeCount,
}: {
  view: View;
  /** When a map applies: its probe prompt count, for the Brain caption. */
  probeCount?: number;
}) {
  const [, bump] = useState(0);
  const showHint = !seen(view);
  const dismiss = () => {
    try {
      window.localStorage.setItem(hintKey(view), "1");
    } catch {
      /* storage unavailable: the hint just reappears next visit */
    }
    bump((n) => n + 1);
  };
  return (
    <div className="view-caption">
      <p className="caption">
        {view === "brain" && probeCount !== undefined
          ? mapCaption(probeCount)
          : CAPTIONS[view]}
      </p>
      {showHint ? (
        <p className="hint" role="status">
          <span>{HINTS[view]}</span>
          <button
            type="button"
            className="link-btn"
            aria-label={`Dismiss hint: ${VIEW_LABELS[view]}`}
            onClick={dismiss}
          >
            Dismiss
          </button>
        </p>
      ) : null}
    </div>
  );
}
