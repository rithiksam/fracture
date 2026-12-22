import { useEffect } from "react";
import { type Run, type RunIndex, type Search, useData } from "./data";
import { Atlas } from "./pages/Atlas";
import { Overview } from "./pages/Overview";
import { Specimen } from "./pages/Specimen";
import { link, useRoute } from "./route";

export function App() {
  const route = useRoute();
  const index = useData<RunIndex>("./data/index.json");
  const id = route.run ?? index.data?.runs[0]?.id;
  const known = index.data?.runs.some((r) => r.id === id);
  const run = useData<Run>(known ? `./data/${id}/run.json` : null);
  const atlas = useData<Search[]>(known ? `./data/${id}/atlas.json` : null);

  useEffect(() => {
    if (route.page !== "overview") window.scrollTo(0, 0);
  }, [route.page, route.key]);
  useEffect(() => {
    if (run.data) document.title = `${run.data.name}: Fracture`;
  }, [run.data]);

  const error = index.error ?? run.error ?? atlas.error;
  return (
    <>
      <header className="bar">
        <a className="wordmark" href="#/" aria-label="Fracture, home">
          <svg viewBox="0 0 198 204" aria-hidden="true">
            <path d="M99 0 156 55 38 138 0 100Z" />
            <path d="M163 73 198 108 98 204 46 154Z" />
          </svg>
          FRACTURE
        </a>
        {index.data && id && (
          <>
            {index.data.runs.length > 1 ? (
              <label className="run-picker">
                <span className="visually-hidden">Experiment</span>
                <select value={id} onChange={(e) => (window.location.hash = link(e.target.value))}>
                  {index.data.runs.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <span className="run-name">{index.data.runs[0]?.name}</span>
            )}
            <nav aria-label="Sections">
              <a href={link(id)} aria-current={route.page === "overview" ? "page" : undefined}>
                Overview
              </a>
              <a href={link(id, "atlas")} aria-current={route.page !== "overview" ? "page" : undefined}>
                Failure atlas
              </a>
            </nav>
          </>
        )}
      </header>
      {error ? (
        <main className="notice">
          <h1>The results could not be read</h1>
          <p>{error}</p>
          <p>
            Start the interface with <code>fracture serve --results ./results</code> from the folder that holds your
            results.
          </p>
        </main>
      ) : index.data && !known ? (
        <main className="notice">
          <h1>There is no experiment at this address</h1>
          <p>
            <a href="#/">Open the first experiment</a>
          </p>
        </main>
      ) : !run.data || !atlas.data || !id ? (
        <main className="notice" aria-busy="true">
          <p>Reading results…</p>
        </main>
      ) : route.page === "atlas" ? (
        <Atlas id={id} run={run.data} searches={atlas.data} query={route.query} />
      ) : route.page === "specimen" && route.key ? (
        <Specimen key={route.key} id={id} run={run.data} searches={atlas.data} specimen={route.key} />
      ) : (
        <Overview id={id} run={run.data} searches={atlas.data} />
      )}
      {run.data?.credit && <footer className="credit">{run.data.credit}</footer>}
    </>
  );
}
