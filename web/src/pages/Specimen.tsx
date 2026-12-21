import { useState } from "react";
import { type Ladder, type Run, type Search, filmUrl, keyOf, percent, sentence, specimenUrl, useData } from "../data";
import { DamageCurve } from "../parts/Charts";
import { Stage } from "../parts/Stage";
import { link } from "../route";

/** "loses 3.1 ml of tumor and invents 0.4 ml", leaving out whichever did not happen. */
function volumeChange(lost: number, invented: number, region: string): string {
  const what = region.toLowerCase();
  const parts = [
    lost >= 0.05 && `loses ${lost.toFixed(1)} ml`,
    invented >= 0.05 && `invents ${invented.toFixed(1)} ml`,
  ].filter(Boolean) as string[];
  if (!parts.length) return `changes less than 0.1 ml of ${what}`;
  parts[0] += ` of ${what}`;
  return parts.join(" and ");
}

export function Specimen({ id, run, searches, specimen }: { id: string; run: Run; searches: Search[]; specimen: string }) {
  const search = searches.find((s) => keyOf(s) === specimen);
  const included = run.viewable && (!run.specimens || run.specimens.includes(specimen));
  const { data: ladder } = useData<Ladder>(search && included ? specimenUrl(id, specimen, "ladder.json") : null);
  const [picked, setPicked] = useState<number | null>(null);
  const [copied, setCopied] = useState(false);
  if (!search) {
    return (
      <main className="notice">
        <h1>This experiment has no such case</h1>
        <p>
          <a href={link(id, "atlas")}>Back to the failure atlas</a>
        </p>
      </main>
    );
  }
  const artifact = run.artifacts.find((a) => a.name === search.artifact)!;
  const start = search.breaking_point ?? 1;
  const opening = ladder ? ladder.steps.findIndex((s) => s.severity >= start - 1e-6) : -1;
  const step = ladder?.steps[picked ?? (opening < 0 ? ladder.steps.length - 1 : opening)];
  const failures = searches.filter((s) => s.id).sort((a, b) => a.id!.localeCompare(b.id!));
  const place = failures.findIndex((s) => s.id === search.id);
  const others = searches.filter((s) => s.sample === search.sample && s.artifact === search.artifact && s.model !== search.model);
  const found = search.diagnosis;
  const command = search.id ? `fracture replay --case ${search.id}` : null;

  return (
    <main className="specimen">
      <nav className="steps" aria-label="Failures">
        <a href={link(id, "atlas", undefined, { artifact: search.artifact })}>All {artifact.title.toLowerCase()} failures</a>
        {place > 0 && <a href={link(id, "specimen", keyOf(failures[place - 1]!))}>Previous</a>}
        {place >= 0 && place < failures.length - 1 && <a href={link(id, "specimen", keyOf(failures[place + 1]!))}>Next</a>}
      </nav>
      <h1>
        {search.breaking_point === null
          ? `${search.model} survives every level of ${artifact.title.toLowerCase()} on this ${run.noun}.`
          : sentence(search, artifact, run.criterion.metric)}
      </h1>
      <div className="specimen-grid">
        {included ? (
          <Stage run={id} specimen={specimen} artifact={artifact} start={start} film={search.id && filmUrl(id, search.id)}
            onStep={(_, index) => setPicked(index)} />
        ) : (
          <div className="stage">
            <div className="film still">
              {search.id && <img src={filmUrl(id, search.id)} alt={`${search.sample} at the breaking point`} />}
              {run.viewable && (
                <p className="film-note">
                  This online copy carries the 3D volumes of {run.specimens!.length} cases. Run <code>fracture serve</code>{" "}
                  to open every case.
                </p>
              )}
            </div>
          </div>
        )}
        <div className="facts">
          {step && (
            <dl className="now" aria-live="polite">
              <div>
                <dt>{run.criterion.title}</dt>
                <dd className={step.failed ? "broken" : undefined}>{step.damage.toFixed(2)}</dd>
              </div>
              <div>
                <dt>Confidence</dt>
                <dd>{step.confidence === null ? "none" : percent(step.confidence)}</dd>
              </div>
              {Object.entries(step.regions).map(([region, dice]) => (
                <div key={region}>
                  <dt>{region} Dice</dt>
                  <dd>{dice === null ? "absent" : dice.toFixed(2)}</dd>
                </div>
              ))}
            </dl>
          )}
          <DamageCurve search={search} threshold={run.criterion.threshold} title={run.criterion.title}
            severity={step?.severity ?? start} />
          {found && (
            <p>
              At its breaking point the model {volumeChange(found.lost_ml, found.invented_ml, found.region)} compared with the clean {run.noun}
              {found.where && found.where !== "central" && `, mostly in the ${found.where} part of the volume`}.
              {found.missing_structures > 0 && ` Separate structures missed outright: ${found.missing_structures}.`}
              {found.false_structures > 0 && ` Separate structures invented: ${found.false_structures}.`}
              {search.silent && " The model's confidence still looks normal here, so nothing would have flagged it."}
            </p>
          )}
          {search.persistence != null && (
            <p>
              {search.persistence === 1
                ? "Every repeat with a different random draw failed too."
                : `${percent(search.persistence)} of repeats with a different random draw failed too.`}
              {search.recoveries.length > 0 && " The model passes again at some higher severity."}
            </p>
          )}
          {others.length > 0 && (
            <p>
              Same {run.noun}, same artifact:{" "}
              {others.map((o, i) => (
                <span key={o.model}>
                  {i > 0 && ", "}
                  <a href={link(id, "specimen", keyOf(o))}>{o.model}</a>{" "}
                  {o.breaking_point === null ? "never breaks" : `breaks at ${o.physical}`}
                </span>
              ))}
              .
            </p>
          )}
          {command && (
            <div className="command">
              <code>{command}</code>
              <button type="button" onClick={() => navigator.clipboard.writeText(command).then(() => setCopied(true))}>
                {copied ? "Copied" : "Copy"}
              </button>
            </div>
          )}
          {search.parameters && (
            <details>
              <summary>Exact parameters</summary>
              <pre>{JSON.stringify(search.parameters, null, 1)}</pre>
            </details>
          )}
        </div>
      </div>
    </main>
  );
}
