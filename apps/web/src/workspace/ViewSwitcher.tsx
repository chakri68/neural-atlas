import type { View } from "./store";
import { hasWebGL2 } from "./webgl";

export const VIEW_LABELS: Record<View, string> = {
  brain: "Brain",
  overview: "Layers",
  units: "Neurons",
};
const ORDER: View[] = ["brain", "overview", "units"];

export interface ViewSwitcherProps {
  view: View;
  onChange: (v: View) => void;
}

export function ViewSwitcher({ view, onChange }: ViewSwitcherProps) {
  const webgl = hasWebGL2();
  return (
    <div className="view-switcher" role="group" aria-label="View">
      {ORDER.map((v, i) => {
        const off = v === "brain" && !webgl;
        return (
          <button
            key={v}
            type="button"
            className={`chip${view === v ? " active" : ""}`}
            aria-pressed={view === v}
            disabled={off}
            title={off ? "Needs WebGL2" : `${VIEW_LABELS[v]} (${i + 1})`}
            onClick={() => onChange(v)}
          >
            {VIEW_LABELS[v]}
          </button>
        );
      })}
    </div>
  );
}
