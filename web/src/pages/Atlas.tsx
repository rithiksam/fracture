import { useEffect, useMemo, useRef, useState } from "react";
import { type Artifact, type Run, type Search, filmUrl, keyOf, modelColor, percent } from "../data";
import { link } from "../route";

const MODES: Record<string, string> = {
  vanished: "Vanished",
  shrunk: "Shrunk",
  overgrown: "Overgrown",
  hallucinated: "Hallucinated",
  fragmented: "Fragmented",
  displaced: "Displaced",
};

type Failure = Search & { id: string; breaking_point: number };

const PAGE = 48;

export function Atlas({ id, run, searches, query }: { id: string; run: Run; searches: Search[]; query: URLSearchParams }) {
  const [shown, setShown] = useState(PAGE);
  const filter = {
    artifact: query.get("artifact"),
    model: query.get("model"),
    mode: query.get("mode"),
    silent: query.get("silent") === "yes",
  };
  const set = (name: string, value: string | null) => {
    const next = new URLSearchParams(query);
    if (value) next.set(name, value);
    else next.delete(name);
    setShown(PAGE);
    window.location.hash = link(id, "atlas", undefined, Object.fromEntries(next));
  };

  const kept = useMemo(
    () =>
      searches.filter(
        (s) =>
          (!filter.model || s.model === filter.model) &&
          (!filter.mode || s.diagnosis?.mode === filter.mode) &&
          (!filter.silent || s.silent),
      ),
    [searches, filter.model, filter.mode, filter.silent],
  );
  const failures = useMemo(
    () =>
      kept
        .filter((s): s is Failure => s.breaking_point !== null && (!filter.artifact || s.artifact === filter.artifact))
        .sort((a, b) => a.id.localeCompare(b.id)),
    [kept, filter.artifact],
  );
  const modes = [...new Set(searches.map((s) => s.diagnosis?.mode).filter((m): m is string => Boolean(m)))];
  const tested = run.artifacts.filter((a) => searches.some((s) => s.artifact === a.name));

  return (
    <main className="atlas">
      <div className="section-head">
        <h1>Failure atlas</h1>
        <p>
          Every dot is {run.noun === "image" ? "an image" : "a scan"} that broke a model, placed at the lowest severity that did it. Point at one to see the
          film; open it to take it apart.
        </p>
      </div>
      <form className="filters" onSubmit={(e) => e.preventDefault()}>
        <label>
          Model
          <select value={filter.model ?? ""} onChange={(e) => set("model", e.target.value)}>
            <option value="">All models</option>
            {run.models.map((m) => (
              <option key={m.id}>{m.id}</option>
            ))}
          </select>
        </label>
        <label>
          Artifact
          <select value={filter.artifact ?? ""} onChange={(e) => set("artifact", e.target.value)}>
            <option value="">All artifacts</option>
            {tested.map((a) => (
              <option key={a.name} value={a.name}>
                {a.title}
              </option>
            ))}
          </select>
        </label>
        {modes.length > 0 && (
          <label>
            What happened
            <select value={filter.mode ?? ""} onChange={(e) => set("mode", e.target.value)}>
              <option value="">Anything</option>
              {modes.map((m) => (
                <option key={m} value={m}>
                  {MODES[m] ?? m}
                </option>
              ))}
            </select>
          </label>
        )}
        <label className="check">
          <input type="checkbox" checked={filter.silent} onChange={(e) => set("silent", e.target.checked ? "yes" : null)} />
          Only failures the model did not notice
        </label>
      </form>

      <FailureMap id={id} run={run} artifacts={tested} searches={kept} active={filter.artifact} onPick={(a) => set("artifact", a)} />

      <div className="section-head">
        <h2>
          {failures.length.toLocaleString()} {failures.length === 1 ? "failure" : "failures"}, weakest perturbation first
        </h2>
        <p className="key">
          <i className="truth" /> annotation <i className="guess" /> prediction
        </p>
      </div>
      {failures.length === 0 ? (
        <p>
          Nothing matches these filters. <a href={link(id, "atlas")}>Clear them</a>
        </p>
      ) : (
        <ol className="sheet">
          {failures.slice(0, shown).map((f) => (
            <li key={f.id}>
              <a href={link(id, "specimen", keyOf(f))}>
                <img src={filmUrl(id, f.id)} alt="" width={240} height={240} loading="lazy" />
                <strong>
                  {run.artifacts.find((a) => a.name === f.artifact)!.title}, {f.physical}
                </strong>
                <span>
                  <i style={{ background: modelColor(run, f.model) }} />
                  {f.model} on {f.sample}
                </span>
              </a>
            </li>
          ))}
        </ol>
      )}
      {failures.length > shown && (
        <button type="button" className="action" onClick={() => setShown(shown + PAGE)}>
          Show {Math.min(PAGE, failures.length - shown)} more
        </button>
      )}
    </main>
  );
}

const DOT = 7;

interface Placed {
  search: Failure;
  x: number;
  y: number;
}

function FailureMap({ id, run, artifacts, searches, active, onPick }: {
  id: string;
  run: Run;
  artifacts: Artifact[];
  searches: Search[];
  active: string | null;
  onPick: (artifact: string | null) => void;
}) {
  const [over, setOver] = useState<Placed | null>(null);
  const frame = useRef<HTMLDivElement>(null);
  const [W, setWidth] = useState(1180);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(280, Math.round(entry!.contentRect.width))));
    observer.observe(frame.current!);
    return () => observer.disconnect();
  }, []);
  // On a narrow screen the row names move above their lines, so the dots get the full width.
  const narrow = W < 720;
  const [LEFT, RIGHT] = narrow ? [0, 0] : [150, 150];
  const x = (s: number) => LEFT + s * (W - LEFT - RIGHT);
  const rows = useMemo(() => {
    const bins = Math.floor((W - LEFT - RIGHT) / DOT);
    let top = narrow ? 0 : 10;
    return artifacts.map((artifact) => {
      const mine = searches.filter((s) => s.artifact === artifact.name);
      const broke = mine.filter((s): s is Failure => s.breaking_point !== null);
      const order = run.models.map((m) => m.id);
      broke.sort((a, b) => order.indexOf(a.model) - order.indexOf(b.model));
      const stacks = new Map<number, number>();
      for (const s of broke) {
        const bin = Math.min(bins - 1, Math.floor(s.breaking_point * bins));
        stacks.set(bin, (stacks.get(bin) ?? 0) + 1);
      }
      const tallest = Math.max(1, ...stacks.values());
      const pitch = Math.min(DOT, 78 / tallest);
      const head = top + 14;
      const height = Math.max(narrow ? 22 : 34, tallest * pitch + 14) + (narrow ? 22 : 0);
      const floor = top + height;
      top = floor + 12;
      const level = new Map<number, number>();
      const placed: Placed[] = broke.map((search) => {
        const bin = Math.min(bins - 1, Math.floor(search.breaking_point * bins));
        const n = level.get(bin) ?? 0;
        level.set(bin, n + 1);
        return { search, x: x((bin + 0.5) / bins), y: floor - 5 - n * pitch };
      });
      return { artifact, placed, floor, name: narrow ? head : floor - 4, held: mine.length - broke.length, total: mine.length };
    });
  }, [artifacts, searches, run.models, W]);
  const height = (rows.at(-1)?.floor ?? 0) + 34;

  const nearest = (event: { clientX: number; clientY: number; currentTarget: SVGSVGElement }) => {
    const box = event.currentTarget.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * W;
    const py = ((event.clientY - box.top) / box.height) * height;
    let best: Placed | null = null;
    let distance = 16 ** 2;
    for (const row of rows)
      for (const p of row.placed) {
        const d = (p.x - px) ** 2 + (p.y - py) ** 2;
        if (d < distance) [best, distance] = [p, d];
      }
    return best;
  };

  return (
    <div className="map">
      <div className="map-inner" ref={frame}>
        <svg viewBox={`0 0 ${W} ${height}`} onPointerMove={(e) => setOver(nearest(e))} onPointerLeave={() => setOver(null)}
          onClick={(e) => {
            const hit = nearest(e);
            if (hit) window.location.hash = link(id, "specimen", keyOf(hit.search));
          }}
          style={{ cursor: over ? "pointer" : undefined }} role="img"
          aria-label="Breaking points by artifact and severity. The list below holds the same failures.">
          {rows.map(({ artifact, placed, floor, name, held, total }) => {
            const dim = active !== null && active !== artifact.name;
            return (
              <g key={artifact.name} opacity={dim ? 0.22 : 1}>
                <text className="row-name" x={0} y={name} onClick={(e) => { e.stopPropagation(); onPick(active === artifact.name ? null : artifact.name); }}>
                  {artifact.title}
                </text>
                <line className="grid" x1={LEFT} x2={W - RIGHT} y1={floor} y2={floor} />
                {placed.map((p) => (
                  <circle key={p.search.id} cx={p.x} cy={p.y} r={DOT / 2 - 0.4} fill={modelColor(run, p.search.model)} />
                ))}
                <text className="tick" x={narrow ? W : W - RIGHT + 14} y={name} textAnchor={narrow ? "end" : "start"}>
                  {held} of {total} never broke
                </text>
              </g>
            );
          })}
          {[0, 0.25, 0.5, 0.75, 1].map((s) => (
            <text key={s} className="tick" x={x(s)} y={height - 8} textAnchor={s === 0 ? "start" : s === 1 ? "end" : "middle"}>
              {percent(s)}
              {s === 0 ? " severity" : ""}
            </text>
          ))}
          {over && <circle className="ring" cx={over.x} cy={over.y} r={DOT} />}
        </svg>
        {over && (
          <div className="tip" style={{ left: `${(over.x / W) * 100}%`, top: `${(over.y / height) * 100}%` }} data-flip={over.x > W * 0.62 || undefined}>
            <img src={filmUrl(id, over.search.id)} alt="" width={168} height={168} />
            <strong>{over.search.physical}</strong>
            <span>
              {over.search.model} on {over.search.sample}
            </span>
          </div>
        )}
      </div>
      <ul className="models">
        {run.models.map((m) => (
          <li key={m.id}>
            <i style={{ background: modelColor(run, m.id) }} />
            {m.id}
          </li>
        ))}
      </ul>
    </div>
  );
}
