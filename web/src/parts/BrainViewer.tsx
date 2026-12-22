import { type KeyboardEvent, type PointerEvent, useEffect, useRef, useState } from "react";
import { loadVolume } from "../brain/nifti";
import { BrainScene } from "../brain/scene";
import { type Ladder, specimenUrl } from "../data";
import { CODE_COLORS } from "./legend";

interface Props {
  run: string;
  specimen: string;
  ladder: Ladder;
  index: number;
  glass: boolean;
  label: string;
  ground: string;
  /** Where the brain sits, away from the middle, as a share of the shorter side. */
  shift?: [number, number];
  /** Start with a whole brain and open it. */
  intro?: boolean;
  onReady?: () => void;
}

const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);
const OPENING = 1900;
const QUARTER = 0.9;

/** The brain in 3D. Drag to turn it. Frames are drawn only while something changes. */
export function BrainViewer({ run, specimen, ladder, index, glass, label, ground, shift = [0, 0], intro = false, onReady }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const scene = useRef<BrainScene | null>(null);
  const goal = useRef({ position: index, shown: "", opened: 0, spin: 0, held: false });
  const wake = useRef(() => {});
  const ready = useRef(onReady);
  ready.current = onReady;
  const [state, setState] = useState<"loading" | "ready" | string>("loading");

  useEffect(() => {
    const element = canvas.current!;
    try {
      const { correct, lost, invented, before } = CODE_COLORS;
      scene.current = new BrainScene(element, { ground, holds: correct, broken: lost, invented, before });
    } catch (error) {
      setState((error as Error).message);
      return;
    }
    const view = scene.current;
    let frame = 0, last = 0;
    const tick = (now: number) => {
      frame = 0;
      const past = Math.min(50, now - last || 16);
      last = now;
      const { position, opened, held } = goal.current;
      let moving = held;
      const rest = position - view.position;
      if (Math.abs(rest) > 0.004) {
        view.position += rest * (1 - Math.exp(-past / 75));
        moving = true;
      } else view.position = position;
      if (opened) {
        const t = Math.min(1, (now - opened) / OPENING);
        view.open = ease(t);
        view.azimuth = view.facing() - (1 - ease(t)) * QUARTER * Math.sign(view.facing());
        if (t === 1) goal.current.opened = 0;
        moving = true;
      }
      if (!held && Math.abs(goal.current.spin) > 0.0002) {
        view.azimuth += goal.current.spin * past;
        goal.current.spin *= Math.exp(-past / 220);
        moving = true;
      }
      if (view.draw(now, moving) || moving) wake.current();
    };
    wake.current = () => {
      if (!frame) frame = requestAnimationFrame(tick);
    };
    const observer = new ResizeObserver(() => {
      view.touch();
      wake.current();
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      wake.current = () => {};
      view.dispose();
      scene.current = null;
    };
  }, [ground]);

  useEffect(() => {
    let current = true;
    const get = (file: string) => loadVolume(specimenUrl(run, specimen, file));
    Promise.all([get("image.nii.gz"), get("codes.nii.gz"), ladder.solid ? null : get("surface.nii.gz")])
      .then(([scans, codes, surface]) => {
        const view = scene.current;
        if (!current || !view) return;
        const first = !goal.current.shown;
        view.load({ scans, codes, surface }, goal.current.shown !== ladder.sample);
        goal.current.shown = ladder.sample;
        if (first) {
          view.position = goal.current.position;
          if (intro && !calm()) {
            view.open = 0;
            goal.current.opened = performance.now() + 250;
          }
        }
        setState("ready");
        wake.current();
        ready.current?.();
      })
      .catch((error: Error) => current && setState(error.message));
    return () => {
      current = false;
    };
  }, [run, specimen, ladder, intro]);

  const [x, y] = shift;
  useEffect(() => {
    goal.current.position = index;
    const view = scene.current;
    if (!view) return;
    view.glass = glass;
    view.shift = [x, y];
    view.touch();
    wake.current();
  }, [index, glass, x, y, state]);

  const turn = (around: number, over: number) => {
    const view = scene.current;
    if (!view) return;
    if (goal.current.opened) {
      goal.current.opened = 0;
      view.open = 1;
    }
    view.azimuth += around;
    view.elevation = Math.min(1.45, Math.max(-1.1, view.elevation + over));
    wake.current();
  };
  const drag = (event: PointerEvent) => {
    if (!goal.current.held) return;
    turn(event.movementX * 0.0075, event.movementY * 0.0075);
    goal.current.spin = event.movementX * 0.0075 * 0.045;
  };
  const release = () => {
    goal.current.held = false;
    wake.current();
  };
  const keys = (event: KeyboardEvent) => {
    const step = { ArrowLeft: [-0.14, 0], ArrowRight: [0.14, 0], ArrowUp: [0, 0.12], ArrowDown: [0, -0.12] }[event.key];
    if (!step) return;
    event.preventDefault();
    turn(step[0]!, step[1]!);
  };

  return (
    <div className="film" data-state={state === "ready" ? "ready" : "waiting"}>
      <canvas ref={canvas} className="brain" role="img" tabIndex={0} aria-label={`${label} Arrow keys turn it.`} onKeyDown={keys}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          goal.current.held = true;
          goal.current.spin = 0;
        }}
        onPointerMove={drag} onPointerUp={release} onPointerCancel={release} />
      {state !== "ready" && (
        <p className="film-note">
          {state === "loading" ? "Loading the scan…" : `This browser could not draw the brain. ${state}`}
        </p>
      )}
    </div>
  );
}
