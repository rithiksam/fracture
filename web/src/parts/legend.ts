/** Colors of the error codes written by the engine (see fracture/spatial.py and figures/style.py). */
export const CODE_COLORS = {
  correct: "#1EDFDB",
  lost: "#F66832",
  invented: "#A78BFA",
  before: "#8A8C93",
} as const;

export const CODE_LEGEND: [string, string][] = [
  ["Correct", CODE_COLORS.correct],
  ["Lost", CODE_COLORS.lost],
  ["Invented", CODE_COLORS.invented],
  ["Wrong when clean", CODE_COLORS.before],
];
