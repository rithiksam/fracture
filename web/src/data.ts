import { useEffect, useState } from "react";

export interface RunIndex {
  live: boolean;
  runs: { id: string; name: string; models: string[]; failures: number; inferences: number }[];
}

export interface Artifact {
  name: string;
  title: string;
  quantity: string;
  /** The quantity at full severity, as words. */
  reach: string;
  unit: string;
  maximum: number;
  spatial: boolean;
  ticks: string[];
}

export interface Curve {
  model: string;
  artifact: string;
  cases: number;
  severity: number[];
  intact: number[];
  low: number[];
  high: number[];
}

export interface SummaryRow {
  model: string;
  artifact: string;
  cases: number;
  broke: number;
  broke_share: number;
  median_breaking_point: number | null;
  tolerance: number;
  tolerance_low: number;
  tolerance_high: number;
}

export interface Finding {
  kind: string;
  claim: string;
  evidence: string;
  model?: string | null;
  artifact?: string;
}

export interface Run {
  name: string;
  credit: string | null;
  task: string;
  regions: string[];
  labeled: boolean;
  criterion: { metric: string; threshold: number; title: string; against: string; rule: string };
  min_baseline: number;
  search: Record<string, number | string>;
  seed: number;
  artifacts: Artifact[];
  models: {
    id: string;
    architecture?: string;
    parameters?: number;
    clean_score: number | null;
    usable: number;
    tested: number;
  }[];
  samples: number;
  inferences: number;
  searches: number;
  failures: number;
  curves: Curve[];
  summary: SummaryRow[];
  silent: { model: string; artifact: string; failures: number; silent: number }[];
  findings: Finding[];
  environment: { python: string; system: string; packages: Record<string, string> };
  hero: string | null;
  /** What one sample is called. */
  noun: "scan" | "image";
  /** False when there is no 3D segmentation to show. */
  viewable: boolean;
  /** Static exports list the specimens whose volumes were included. */
  specimens?: string[];
  films?: number;
}

export interface Diagnosis {
  region: string;
  mode: string;
  lost_ml: number;
  invented_ml: number;
  missing_structures: number;
  false_structures: number;
  fragments_gained: number;
  boundary_shift_mm: number;
  where: string;
}

export interface Search {
  model: string;
  sample: string;
  artifact: string;
  curve: [number, number][];
  breaking_point: number | null;
  strongest: [number, number];
  recoveries: [number, number][];
  evaluations: number;
  id?: string;
  physical?: string;
  damage?: number;
  persistence?: number | null;
  diagnosis?: Diagnosis | null;
  parameters?: Record<string, unknown>;
  confidence?: number | null;
  silent?: boolean;
}

export interface Step {
  severity: number;
  label: string;
  damage: number;
  failed: boolean;
  confidence: number | null;
  regions: Record<string, number | null>;
  hd95_mm: number | null;
  volume_ml: number | null;
}

export interface Ladder {
  model: string;
  sample: string;
  artifact: string;
  region: string;
  channel: string;
  steps: Step[];
  solid: boolean;
  focus: [number, number, number];
}

const cache = new Map<string, Promise<unknown>>();

export function load<T>(path: string): Promise<T> {
  let pending = cache.get(path);
  if (!pending) {
    pending = fetch(path).then(async (response) => {
      if (!response.ok) {
        const detail = await response.json().catch(() => null);
        throw new Error(detail?.detail ?? `${path} could not be loaded (${response.status})`);
      }
      return response.json();
    });
    pending.catch(() => cache.delete(path));
    cache.set(path, pending);
  }
  return pending as Promise<T>;
}

export type Loaded<T> = { data?: T; error?: string };

export function useData<T>(path: string | null): Loaded<T> {
  const [state, setState] = useState<Loaded<T> & { path?: string | null }>({});
  useEffect(() => {
    if (!path) return;
    let current = true;
    load<T>(path).then(
      (data) => current && setState({ data, path }),
      (error: Error) => current && setState({ error: error.message, path }),
    );
    return () => {
      current = false;
    };
  }, [path]);
  return state.path === path ? state : {};
}

export const keyOf = (s: { model: string; sample: string; artifact: string }) =>
  `${s.model}~${s.sample}~${s.artifact}`;

export const specimenUrl = (run: string, key: string, file: string) =>
  `./data/${run}/specimens/${encodeURIComponent(key)}/${file}`;

export const filmUrl = (run: string, id: string) => `./data/${run}/films/${id}.webp`;

const MODEL_COLORS = ["#F66832", "#14B3AF", "#9B7DF5"];

export function modelColor(run: Run, id: string): string {
  return MODEL_COLORS[run.models.findIndex((m) => m.id === id) % MODEL_COLORS.length] ?? "#A2A4AB";
}

export const percent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`;

const VERBS: Record<string, (region: string) => string> = {
  vanished: (r) => `loses the ${r}`,
  shrunk: (r) => `misses part of the ${r}`,
  overgrown: (r) => `draws the ${r} too large`,
  hallucinated: (r) => `invents ${r} that is not there`,
  fragmented: (r) => `breaks the ${r} into pieces`,
  displaced: (r) => `puts the ${r} in the wrong place`,
};

export function sentence(search: Search, artifact: Artifact, metric?: string): string {
  const cause = `With ${artifact.title.toLowerCase()} at ${search.physical ?? percent(search.breaking_point ?? 1)}`;
  const found = search.diagnosis;
  const what = found ? VERBS[found.mode]?.(found.region.toLowerCase()) : null;
  const model = search.model.replaceAll("-", "-\u2060"); // keeps "ResNet-50" on one line
  return `${cause}, ${model} ${what ?? (metric === "label_flip" ? "changes its answer" : "fails")}.`;
}
