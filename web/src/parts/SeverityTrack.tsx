import { type KeyboardEvent, type PointerEvent, useEffect, useRef, useState } from "react";
import type { Step } from "../data";

interface Props {
  steps: Step[];
  index: number;
  onChange: (index: number) => void;
  quantity: string;
  /** Plays from the start to this step once, unless someone takes over. */
  playTo?: number | null;
}

const DROP = 11;
const HEIGHT = 64;
const BASE = 34;

/** A slider whose track is the result: it is knocked out of line wherever the model is broken. */
export function SeverityTrack({ steps, index, onChange, quantity, playTo = null }: Props) {
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  /** The step to stop at while playing. */
  const [until, setUntil] = useState<number | null>(null);
  const playing = until !== null;

  useEffect(() => {
    if (playTo !== null) setUntil(playTo);
  }, [playTo]);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width));
    if (frame.current) observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    if (until === null) return;
    const timer = setTimeout(() => {
      if (index >= until) setUntil(null);
      else onChange(index + 1);
    }, 170);
    return () => clearTimeout(timer);
  }, [until, index, onChange]);

  const x = (severity: number) => 8 + severity * (width - 16);
  // Consecutive steps with the same verdict form one piece of track.
  const pieces: { from: number; to: number; failed: boolean }[] = [];
  steps.forEach((step, i) => {
    const last = pieces[pieces.length - 1];
    const middle = i ? (steps[i - 1]!.severity + step.severity) / 2 : 0;
    if (last && last.failed === step.failed) last.to = step.severity;
    else {
      if (last) last.to = middle;
      pieces.push({ from: middle, to: step.severity, failed: step.failed });
    }
  });

  const pick = (event: PointerEvent) => {
    const box = frame.current!.getBoundingClientRect();
    const share = (event.clientX - box.left - 8) / (box.width - 16);
    onChange(Math.round(Math.min(1, Math.max(0, share)) * (steps.length - 1)));
  };
  const move = (event: KeyboardEvent) => {
    const jump = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 5, PageDown: -5 }[event.key];
    const next = event.key === "Home" ? 0 : event.key === "End" ? steps.length - 1 : jump ? index + jump : null;
    if (next === null) return;
    event.preventDefault();
    setUntil(null);
    onChange(Math.min(steps.length - 1, Math.max(0, next)));
  };

  const step = steps[index]!;
  const handle = { x: x(step.severity), y: BASE + (step.failed ? DROP : 0) };
  return (
    <div className="track">
      <button
        type="button"
        className="play"
        onClick={() => {
          if (!playing && index >= steps.length - 1) onChange(0);
          setUntil(playing ? null : steps.length - 1);
        }}
      >
        {playing ? "Pause" : "Play"}
      </button>
      <div
        ref={frame}
        className="rail"
        role="slider"
        tabIndex={0}
        aria-label={`Severity, ${quantity}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(step.severity * 100)}
        aria-valuetext={`${step.label}, ${step.failed ? "broken" : "intact"}`}
        onKeyDown={move}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          setUntil(null);
          pick(event);
        }}
        onPointerMove={(event) => event.buttons === 1 && pick(event)}
      >
        <svg width={width} height={HEIGHT} aria-hidden="true">
          {pieces.map((piece, i) => {
            const y = BASE + (piece.failed ? DROP : 0);
            const enter = i > 0 ? 3 : 0;
            const leave = i < pieces.length - 1 ? 3 : 0;
            const tilt = piece.failed ? -1 : 1;
            // Broken ends are ragged: each piece leans towards the gap it came from.
            return (
              <path
                key={`${piece.from}-${piece.failed}`}
                className={piece.failed ? "piece broken" : "piece"}
                d={[
                  enter ? `M${x(piece.from) + enter - 2} ${y + tilt * 5} L${x(piece.from) + enter + 2} ${y}` : `M${x(piece.from)} ${y}`,
                  `L${x(piece.to) - leave - 2} ${y}`,
                  leave ? `L${x(piece.to) - leave + 2} ${y + tilt * 5}` : `L${x(piece.to)} ${y}`,
                ].join(" ")}
              />
            );
          })}
          <line className="caliper" x1={handle.x} x2={handle.x} y1={handle.y - 11} y2={handle.y + 11} />
        </svg>
        <output
          className={step.failed ? "reading broken" : "reading"}
          style={{ left: Math.min(Math.max(handle.x, 34), width - 34) }}
        >
          {step.severity === 0 ? "clean" : step.label}
        </output>
      </div>
    </div>
  );
}
