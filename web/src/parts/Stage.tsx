import { Suspense, lazy, useState } from "react";
import { type Artifact, type Ladder, specimenUrl, useData } from "../data";
import { CODE_LEGEND } from "./legend";
import { SeverityTrack } from "./SeverityTrack";
import type { View } from "./FilmViewer";

const FilmViewer = lazy(() => import("./FilmViewer"));

interface Props {
  run: string;
  specimen: string;
  artifact: Artifact;
  /** Severity to open at; the viewer snaps to the nearest step. */
  start: number;
  onStep?: (ladder: Ladder, index: number) => void;
  initialView?: View;
  film?: string;
}

/** Viewer, legend and severity track: one instrument, used on the overview and case pages. */
export function Stage({ run, specimen, artifact, start, onStep, initialView = "planes", film }: Props) {
  const { data: ladder, error } = useData<Ladder>(specimenUrl(run, specimen, "ladder.json"));
  const [chosen, setChosen] = useState<number | null>(null);
  const [view, setView] = useState<View>(initialView);

  if (error || !ladder) {
    return (
      <div className="stage">
        <div className="film" data-state="waiting">
          {film && <img className="film-still" src={film} alt="" />}
          <p className="film-note">{error ?? "Running this case at 21 severities…"}</p>
        </div>
      </div>
    );
  }
  const opening = ladder.steps.findIndex((s) => s.severity >= start - 1e-6);
  const index = chosen ?? (opening < 0 ? ladder.steps.length - 1 : opening);
  const step = ladder.steps[index]!;
  const change = (next: number) => {
    setChosen(next);
    onStep?.(ladder, next);
  };
  const label = `${ladder.channel} scan of ${ladder.sample} with ${artifact.title.toLowerCase()} at ${step.label}. ${ladder.region} prediction by ${ladder.model} is ${step.failed ? "broken" : "intact"}.`;
  return (
    <div className="stage">
      <Suspense fallback={<div className="film" data-state="waiting" />}>
        <FilmViewer run={run} specimen={specimen} ladder={ladder} index={index} view={view} label={label} />
      </Suspense>
      <div className="stage-tools">
        <ul className="codes" aria-label={`Colors, for ${ladder.region}`}>
          {CODE_LEGEND.map(([name, color]) => (
            <li key={name}>
              <i style={{ background: color }} />
              {name}
            </li>
          ))}
        </ul>
        <div className="views" role="group" aria-label="View">
          <button type="button" aria-pressed={view === "planes"} onClick={() => setView("planes")}>
            Slices
          </button>
          <button type="button" aria-pressed={view === "head"} onClick={() => setView("head")}>
            3D
          </button>
        </div>
      </div>
      <SeverityTrack steps={ladder.steps} index={index} onChange={change} quantity={artifact.quantity} onFilm />
    </div>
  );
}
