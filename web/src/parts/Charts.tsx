import { type PointerEvent, useState } from "react";
import { type Artifact, type Curve, type Run, type Search, modelColor, percent } from "../data";

const path = (points: [number, number][]) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("");

/** Share of cases intact by severity for one artifact, every model on one axis. */
export function FragilityPanel({ run, artifact, curves, href }: { run: Run; artifact: Artifact; curves: Curve[]; href: string }) {
  const [at, setAt] = useState<number | null>(null);
  const W = 280;
  const H = 150;
  const left = 34;
  const x = (s: number) => left + s * (W - left - 6);
  const y = (v: number) => 8 + (1 - v) * (H - 30);
  const steps = curves[0]?.severity ?? [];
  const point = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const share = (((event.clientX - box.left) / box.width) * W - left) / (W - left - 6);
    setAt(Math.round(Math.min(1, Math.max(0, share)) * (steps.length - 1)));
  };
  const severity = at === null ? null : steps[at]!;
  return (
    <figure className="fragility">
      <figcaption>
        <a href={href}>{artifact.title}</a>
        <span>
          {severity === null ? artifact.reach : `at ${percent(severity)} severity`}
        </span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} onPointerMove={point} onPointerLeave={() => setAt(null)} role="img"
        aria-label={`Share of cases intact under ${artifact.title.toLowerCase()}. The table below holds the same numbers.`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line className="grid" x1={left} x2={W - 6} y1={y(v)} y2={y(v)} />
            <text className="tick" x={left - 6} y={y(v) + 3.5} textAnchor="end">
              {percent(v)}
            </text>
          </g>
        ))}
        {[0, 0.5, 1].map((s) => (
          <text key={s} className="tick" x={x(s)} y={H - 5} textAnchor={s === 1 ? "end" : s ? "middle" : "start"}>
            {percent(s)}
          </text>
        ))}
        {curves.map((c) => (
          <path key={`${c.model} band`} fill={modelColor(run, c.model)} opacity={0.18}
            d={`${path(c.severity.map((s, i) => [x(s), y(c.high[i]!)]))}${path(c.severity.map((s, i): [number, number] => [x(s), y(c.low[i]!)]).reverse()).replace("M", "L")}Z`} />
        ))}
        {curves.map((c) => (
          <path key={c.model} className="line" stroke={modelColor(run, c.model)} d={path(c.severity.map((s, i) => [x(s), y(c.intact[i]!)]))} />
        ))}
        {severity !== null && (
          <>
            <line className="cross" x1={x(severity)} x2={x(severity)} y1={y(1)} y2={y(0)} />
            {curves.map((c) => (
              <circle key={c.model} className="dot" cx={x(severity)} cy={y(c.intact[at!]!)} r={4.5} fill={modelColor(run, c.model)} />
            ))}
          </>
        )}
      </svg>
      <dl className="readout" aria-hidden="true" data-idle={at === null || undefined}>
        {curves.map((c) => (
          <div key={c.model}>
            <dt>
              <i style={{ background: modelColor(run, c.model) }} />
              {c.model}
            </dt>
            <dd>{at === null ? "" : percent(c.intact[at]!)}</dd>
          </div>
        ))}
      </dl>
    </figure>
  );
}

/** Damage against severity for one search, with every inference the search spent. */
export function DamageCurve({ search, threshold, title, severity }: { search: Search; threshold: number; title: string; severity: number }) {
  const W = 460;
  const H = 210;
  const left = 40;
  const points = search.curve;
  const top = Math.max(threshold * 1.35, ...points.map(([, d]) => d)) * 1.06;
  const low = Math.min(0, ...points.map(([, d]) => d));
  const x = (s: number) => left + s * (W - left - 8);
  const y = (d: number) => 10 + ((top - d) / (top - low)) * (H - 44);
  const ticks = [0, threshold, ...(top > threshold * 2 ? [Math.floor(top * 10) / 10] : [])];
  // Put the label at whichever end of the limit line the curve leaves clear.
  const trace = points.flatMap(([s, d], i) => {
    const [s0, d0] = points[i - 1] ?? [s, d];
    return Array.from({ length: 12 }, (_, k): [number, number] => [x(s0 + ((s - s0) * k) / 11), y(d0 + ((d - d0) * k) / 11)]);
  });
  const spots = [
    { x: W - 8, anchor: "end" as const, dy: -6 },
    { x: left + 6, anchor: "start" as const, dy: -6 },
    { x: W - 8, anchor: "end" as const, dy: 14 },
    { x: left + 6, anchor: "start" as const, dy: 14 },
  ];
  const crowd = (spot: (typeof spots)[number]) => {
    const [x0, x1] = spot.anchor === "end" ? [spot.x - 74, spot.x] : [spot.x, spot.x + 74];
    const [y0, y1] = [y(threshold) + spot.dy - 13, y(threshold) + spot.dy + 4];
    const near = ([px, py]: [number, number]) => px > x0 - 6 && px < x1 + 6 && py > y0 - 6 && py < y1 + 6;
    return trace.filter(near).length + (x(severity) > x0 - 4 && x(severity) < x1 + 4 ? 1 : 0);
  };
  const label = spots.reduce((best, spot) => (crowd(spot) < crowd(best) ? spot : best));
  return (
    <figure className="damage">
      <figcaption>
        {title} by severity. Each dot is one inference the search asked for.
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${title} rises with severity; ${points.length - 1} inferences.`}>
        {ticks.map((t) => (
          <text key={t} className="tick" x={left - 8} y={y(t) + 4} textAnchor="end">
            {Number(t.toFixed(2))}
          </text>
        ))}
        <line className="grid" x1={left} x2={W - 8} y1={y(0)} y2={y(0)} />
        <line className="limit" x1={left} x2={W - 8} y1={y(threshold)} y2={y(threshold)} />
        <text className="tick" x={label.x} y={y(threshold) + label.dy} textAnchor={label.anchor}>
          failure limit
        </text>
        <line className="cross" x1={x(severity)} x2={x(severity)} y1={8} y2={H - 30} />
        <path className="line" stroke="var(--ink)" d={path(points.map(([s, d]) => [x(s), y(d)]))} />
        {points.slice(1).map(([s, d]) => (
          <circle key={s} className={d > threshold ? "dot broken" : "dot"} cx={x(s)} cy={y(d)} r={4.5}>
            <title>{`${percent(s, 1)} severity, ${d.toFixed(3)}`}</title>
          </circle>
        ))}
        {[0, 0.5, 1].map((s) => (
          <text key={s} className="tick" x={x(s)} y={H - 8} textAnchor={s === 1 ? "end" : s ? "middle" : "start"}>
            {percent(s)}
          </text>
        ))}
      </svg>
    </figure>
  );
}
