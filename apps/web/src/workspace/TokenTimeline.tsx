import { useEffect, useRef, useState } from "react";
import type { TraceSummary } from "../trace/provider";
import { HelpLink } from "./HelpLink";
import { SPEEDS } from "./store";
import { tokenText } from "./tokenText";

export interface TokenTimelineProps {
  summary: TraceSummary;
  position: number;
  playing: boolean;
  speed: number;
  onPosition(p: number): void;
  onStep(d: 1 | -1): void;
  onTogglePlay(): void;
  onSpeed(s: number): void;
}

const GROUPS = [
  { phase: "prompt", label: "Reading your prompt" },
  { phase: "generated", label: "Generating" },
] as const;

export function TokenTimeline(p: TokenTimelineProps) {
  const n = p.summary.tokens.length;
  const active = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    active.current?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [p.position]);
  const [scrubbing, setScrubbing] = useState(false);
  useEffect(() => {
    if (!scrubbing) return;
    const end = () => setScrubbing(false);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
    return () => {
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
    };
  }, [scrubbing]);
  return (
    <div className={`timeline${scrubbing ? " scrubbing" : ""}`}>
      <div className="controls">
        <HelpLink
          page="how-it-works"
          anchor="reading-your-prompt-and-generating"
          label="Help: the timeline"
        />
        <button
          type="button"
          className="icon-btn"
          aria-label="Previous token"
          onClick={() => p.onStep(-1)}
        >
          ‹
        </button>
        <button
          type="button"
          className="icon-btn primary"
          aria-label={p.playing ? "Pause" : "Play"}
          onClick={p.onTogglePlay}
        >
          {p.playing ? "❚❚" : "▶"}
        </button>
        <button
          type="button"
          className="icon-btn"
          aria-label="Next token"
          onClick={() => p.onStep(1)}
        >
          ›
        </button>
        <input
          type="range"
          className="scrubber"
          aria-label="Token position"
          min={0}
          max={Math.max(0, n - 1)}
          value={p.position}
          onPointerDown={() => setScrubbing(true)}
          onChange={(e) => p.onPosition(Number(e.target.value))}
        />
        <span className="muted">{`Token ${p.position} / ${n - 1}`}</span>
        <label className="muted">
          Speed{" "}
          <select
            aria-label="Playback speed"
            value={p.speed}
            onChange={(e) => p.onSpeed(Number(e.target.value))}
          >
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {`${s} tokens/s`}
              </option>
            ))}
          </select>
        </label>
        <span className="muted hint">
          Space play · ←/→ step · F fit · Esc clear
        </span>
      </div>
      <div className="groups">
        {GROUPS.map((g) => {
          const toks = p.summary.tokens.filter((t) => t.phase === g.phase);
          if (toks.length === 0) return null;
          return (
            <div className="group" key={g.phase}>
              <span className="group-label">{g.label}</span>
              <div className="toks">
                {toks.map((t) => {
                  const on = t.position === p.position;
                  const dim = t.role === "special" || t.role === "template";
                  return (
                    <button
                      key={t.position}
                      type="button"
                      ref={on ? active : undefined}
                      aria-label={`Token ${t.position}: ${t.piece}`}
                      aria-pressed={on}
                      title={t.recorded ? t.piece : `${t.piece} (Not recorded)`}
                      className={`tok${on ? " on" : ""}${dim ? " dim" : ""}${t.recorded ? "" : " hatch"}`}
                      onClick={() => p.onPosition(t.position)}
                    >
                      {tokenText(t.piece)}
                    </button>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
