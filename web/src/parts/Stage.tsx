import { Suspense, lazy, useState } from "react";
import { type Artifact, type Ladder, specimenUrl, useData } from "../data";
import { BrainViewer } from "./BrainViewer";
import { CODE_LEGEND } from "./legend";
import { SeverityTrack } from "./SeverityTrack";

const FilmViewer = lazy(() => import("./FilmViewer"));

type View = "cut" | "glass" | "slices";
const VIEWS: [View, string][] = [["cut", "Cut open"], ["glass", "Glass"], ["slices", "Slices"]];

export const describe = (ladder: Ladder, index: number, artifact: Artifact) => {
  const step = ladder.steps[index]!;
  return `${ladder.channel} scan of ${ladder.sample} with ${artifact.title.toLowerCase()} at ${step.label}. ${ladder.region} prediction by ${ladder.model} is ${step.failed ? "broken" : "intact"}.`;
};

export function Legend({ ladder }: { ladder: Ladder }) {
  return (
    <ul className="codes" aria-label={`Colors, for ${ladder.region}`}>
      {CODE_LEGEND.map(([name, color]) => (
        <li key={name}>
          <i style={{ background: color }} />
          {name}
        </li>
      ))}
    </ul>
  );
}

interface Props {
  run: string;
  specimen: string;
  artifact: Artifact;
  /** Severity to open at; the viewer snaps to the nearest step. */
  start: number;
  onStep?: (ladder: Ladder, index: number) => void;
  film?: string;
}

/** Viewer, legend and severity track of one case. */
export function Stage({ run, specimen, artifact, start, onStep, film }: Props) {
  const { data: ladder, error } = useData<Ladder>(specimenUrl(run, specimen, "ladder.json"));
  const [chosen, setChosen] = useState<number | null>(null);
  const [view, setView] = useState<View>("cut");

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
  const change = (next: number) => {
    setChosen(next);
    onStep?.(ladder, next);
  };
  const shared = { run, specimen, ladder, index, label: describe(ladder, index, artifact) };
  return (
    <div className="stage">
      {view === "slices" ? (
        <Suspense fallback={<div className="film" data-state="waiting" />}>
          <FilmViewer {...shared} />
        </Suspense>
      ) : (
        <BrainViewer {...shared} glass={view === "glass"} ground="#14161B" />
      )}
      <div className="stage-tools">
        <Legend ladder={ladder} />
        <div className="views" role="group" aria-label="View">
          {VIEWS.map(([name, title]) => (
            <button key={name} type="button" aria-pressed={view === name} onClick={() => setView(name)}>
              {title}
            </button>
          ))}
        </div>
      </div>
      <SeverityTrack steps={ladder.steps} index={index} onChange={change} quantity={artifact.quantity} />
    </div>
  );
}
