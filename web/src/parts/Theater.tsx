import { useEffect, useState } from "react";
import { type Ladder, type Run, type Search, keyOf, percent, sentence, specimenUrl, useData } from "../data";
import { link } from "../route";
import { BrainViewer } from "./BrainViewer";
import { SeverityTrack } from "./SeverityTrack";
import { Legend, describe } from "./Stage";

const WIDE = "(min-width: 901px)";

function useWide(): boolean {
  const [wide, setWide] = useState(() => window.matchMedia(WIDE).matches);
  useEffect(() => {
    const query = window.matchMedia(WIDE);
    const update = () => setWide(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return wide;
}

/** The opening scene: one real scan that the visitor can break, with every network and artifact tried on it. */
export function Theater({ id, run, searches, hero }: { id: string; run: Run; searches: Search[]; hero: Search }) {
  const wide = useWide();
  const [chosen, setChosen] = useState({ model: hero.model, artifact: hero.artifact });
  const [step, setStep] = useState<number | null>(null);
  const [glass, setGlass] = useState(false);
  const [playTo, setPlayTo] = useState<number | null>(null);

  // A static copy carries the volumes of a few cases only.
  const open = searches.filter((s) => s.sample === hero.sample && (!run.specimens || run.specimens.includes(keyOf(s))));
  const models = run.models.filter((m) => open.some((s) => s.model === m.id && s.artifact === chosen.artifact));
  const artifacts = run.artifacts.filter((a) => open.some((s) => s.artifact === a.name && s.model === chosen.model));
  const search = open.find((s) => s.model === chosen.model && s.artifact === chosen.artifact) ?? hero;
  const artifact = run.artifacts.find((a) => a.name === search.artifact)!;
  const fresh = useData<Ladder>(specimenUrl(id, keyOf(search), "ladder.json"));
  // The last scene stays up while the next one is computed.
  const [ladder, setLadder] = useState<Ladder | null>(null);
  useEffect(() => {
    if (fresh.data) setLadder(fresh.data);
  }, [fresh.data]);

  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const breaks = ladder ? ladder.steps.findIndex((s) => s.failed) : -1;
  const index = step ?? (still && breaks > 0 ? breaks : 0);
  const now = ladder?.steps[index];
  const start = () => {
    if (step !== null || still || !ladder) return;
    // Let the brain open first, then turn the damage up until a little after the break.
    const until = breaks > 0 ? Math.min(ladder.steps.length - 1, breaks + 2) : ladder.steps.length - 1;
    setTimeout(() => setPlayTo(until), 2100);
  };
  const dice = now && ladder ? now.regions[ladder.region] : null;

  return (
    <section className="theater">
      {ladder && (
        <BrainViewer run={id} specimen={`${ladder.model}~${ladder.sample}~${ladder.artifact}`} ladder={ladder} index={index}
          glass={glass} label={describe(ladder, index, run.artifacts.find((a) => a.name === ladder.artifact)!)} ground="#0E0F13"
          shift={wide ? [0.3, 0.075] : [0, 0]} intro onReady={start} />
      )}
      {!ladder && <p className="theater-note">{fresh.error ?? `Running this ${run.noun} through the network at 21 severities…`}</p>}
      <div className="theater-words">
        <h1>
          {search.breaking_point === null
            ? `${search.model} survives every level of ${artifact.title.toLowerCase()} on this ${run.noun}.`
            : sentence(search, artifact, run.criterion.metric)}
        </h1>
        <p>
          This is {hero.sample}, one of {run.samples} real {run.noun}s in this run. Drag the track to damage it. The cut faces
          show the {run.noun} the network receives, and the shape inside is what it still finds.
        </p>
        {now && ladder && (
          <dl className="gauges" aria-live="off">
            <div>
              <dd className={now.failed ? "broken" : undefined}>{dice === null || dice === undefined ? "none" : dice.toFixed(2)}</dd>
              <dt>{ladder.region} Dice</dt>
            </div>
            {now.confidence !== null && (
              <div>
                <dd>{percent(now.confidence)}</dd>
                <dt>The network's confidence</dt>
              </div>
            )}
          </dl>
        )}
      </div>
      <div className="theater-desk">
        <div className="stage-tools">
          <div className="picks">
            {models.length > 1 && (
              <div className="views" role="group" aria-label="Network">
                {models.map((m) => (
                  <button key={m.id} type="button" aria-pressed={m.id === search.model} onClick={() => setChosen({ ...chosen, model: m.id })}>
                    {m.id}
                  </button>
                ))}
              </div>
            )}
            {artifacts.length > 1 && (
              <label>
                <span className="visually-hidden">Damage</span>
                <select value={search.artifact} onChange={(e) => setChosen({ ...chosen, artifact: e.target.value })}>
                  {artifacts.map((a) => (
                    <option key={a.name} value={a.name}>
                      {a.title}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {!fresh.data && ladder && <span role="status">Running the network…</span>}
          </div>
          {ladder && <Legend ladder={ladder} />}
          <div className="views" role="group" aria-label="View">
            <button type="button" aria-pressed={!glass} onClick={() => setGlass(false)}>Cut open</button>
            <button type="button" aria-pressed={glass} onClick={() => setGlass(true)}>Glass</button>
          </div>
        </div>
        {ladder && <SeverityTrack steps={ladder.steps} index={index} onChange={setStep} quantity={artifact.quantity} playTo={playTo} />}
      </div>
      <a className="theater-more" href={link(id, "atlas")}>
        See all {run.failures.toLocaleString()} failures
      </a>
    </section>
  );
}
