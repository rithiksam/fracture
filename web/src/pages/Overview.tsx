import { type Run, type Search, keyOf, modelColor, percent, sentence } from "../data";
import { FragilityPanel } from "../parts/Charts";
import { Stage } from "../parts/Stage";
import { link } from "../route";

export function Overview({ id, run, searches }: { id: string; run: Run; searches: Search[] }) {
  const hero = searches.find((s) => keyOf(s) === run.hero);
  const artifact = hero && run.artifacts.find((a) => a.name === hero.artifact);
  const tested = run.artifacts.filter((a) => run.curves.some((c) => c.artifact === a.name));
  return (
    <main>
      {hero && artifact ? (
        <section className="hero">
          <div className="hero-words">
            <h1>{sentence(hero, artifact)}</h1>
            <p>
              {(run.failures - 1).toLocaleString()} more failures came out of {run.inferences.toLocaleString()} inferences on{" "}
              {run.samples} {run.noun}s. Drag the track to break this {run.noun} yourself: it snaps where the model
              does.
            </p>
            <p>
              <a className="action" href={link(id, "atlas")}>
                Open the failure atlas
              </a>
            </p>
          </div>
          <Stage run={id} specimen={run.hero!} artifact={artifact} start={0} initialView="head" />
        </section>
      ) : (
        <section className="plain-hero">
          <h1>{run.name}</h1>
          <p>
            {run.failures.toLocaleString()} failures in {run.inferences.toLocaleString()} inferences.
          </p>
        </section>
      )}

      {!run.labeled && (
        <p className="warning">
          This dataset has no ground truth. Everything here measures change from the clean prediction, not lost accuracy.
        </p>
      )}

      <section className="band findings" aria-labelledby="findings">
        <h2 id="findings">What the experiment found</h2>
        <ul>
          {run.findings.map((f) => (
            <li key={f.claim}>
              <h3>
                {f.artifact ? (
                  <a href={link(id, "atlas", undefined, { artifact: f.artifact })}>{f.claim}</a>
                ) : (
                  f.claim
                )}
              </h3>
              <p>{f.evidence}</p>
            </li>
          ))}
        </ul>
      </section>

      <section className="band" aria-labelledby="curves">
        <div className="section-head">
          <h2 id="curves">Cases still intact as severity rises</h2>
          <p>
            {run.criterion.rule} Shaded bands are 95% intervals.
          </p>
          <ul className="models">
            {run.models.map((m) => (
              <li key={m.id}>
                <i style={{ background: modelColor(run, m.id) }} />
                {m.id}
              </li>
            ))}
          </ul>
        </div>
        <div className="panels">
          {tested.map((a) => (
            <FragilityPanel key={a.name} run={run} artifact={a} curves={run.curves.filter((c) => c.artifact === a.name)}
              href={link(id, "atlas", undefined, { artifact: a.name })} />
          ))}
        </div>
      </section>

      <section className="band" aria-labelledby="table">
        <div className="section-head">
          <h2 id="table">Severity an average case survives</h2>
          <p>
            The area under each curve above, with its 95% interval. Cases that never broke count as 100%. A model is orange
            when its whole interval lies below every other model's.
          </p>
        </div>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th scope="col">Artifact</th>
                {run.models.map((m) => (
                  <th scope="col" key={m.id}>
                    {m.id}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tested.map((a) => {
                const rows = run.models.map((m) => run.summary.find((s) => s.model === m.id && s.artifact === a.name));
                const clearlyWeakest = (i: number) =>
                  rows.length > 1 &&
                  rows.every((other, j) => i === j || (rows[i]?.tolerance_high ?? 1) < (other?.tolerance_low ?? 0));
                return (
                  <tr key={a.name}>
                    <th scope="row">{a.title}</th>
                    {rows.map((r, i) => (
                      <td key={run.models[i]!.id} className={clearlyWeakest(i) ? "weakest" : undefined}>
                        {r ? (
                          <>
                            {percent(r.tolerance)}
                            <small>
                              {percent(r.tolerance_low)} to {percent(r.tolerance_high)}
                            </small>
                          </>
                        ) : (
                          "not tested"
                        )}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="band method" aria-labelledby="method">
        <h2 id="method">How this was measured</h2>
        <dl>
          {run.models.map((m) => (
            <div key={m.id}>
              <dt>{m.id}</dt>
              <dd>
                {m.parameters ? `${(m.parameters / 1e6).toFixed(1)} M parameters. ` : ""}
                {m.clean_score !== null ? `Clean score ${m.clean_score.toFixed(2)}. ` : ""}
                Tested on the {m.usable} of {m.tested} {run.noun}s it handled when clean (score of at least {run.min_baseline}).
              </dd>
            </div>
          ))}
          <div>
            <dt>Failure</dt>
            <dd>
              {run.criterion.rule} Measured against {run.criterion.against}.
            </dd>
          </div>
          <div>
            <dt>Reproducing it</dt>
            <dd>
              Seed {run.seed}, Python {run.environment.python},{" "}
              {Object.entries(run.environment.packages)
                .map(([name, version]) => `${name} ${version}`)
                .join(", ")}
              .
            </dd>
          </div>
        </dl>
      </section>
    </main>
  );
}
