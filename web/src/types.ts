export interface Dial {
  limit: number;
  labelled: number;
  kept: number;
  broken: number;
  example: { threshold: number | null; kept: number; wrong: number; upper: number };
}
export interface Change {
  change: string;
  policy: string;
  runs: number;
  error_before: number | null;
  error_after: number | null;
  kept_after: number;
  wrong_sent: number;
  false_alarms: number;
  noticed: number;
  delay: number | null;
}
export interface Track {
  what: string;
  alarms: [number, string][];
}
export interface Study {
  questions: { all: number; trained_on: number; world: number; answers: number };
  limit: number;
  labelled: number;
  runs: number;
  answerers: { name: string; right: number; auc: number | null }[];
  dial: Dial[];
  methods: { route: string; alpha: number; method: string; broken: number; kept: number }[];
  changes: Change[];
  replays: { change: string; "no monitor": Track; "all three": Track }[];
  world: [score: number, text: string, answer: string, gold: string][];
}

export const pct = (v: number) => `${Math.round(v * 1000) / 10}%`;
export const topic = (s: string) => s.replaceAll("_", " ").replace("?", "").toLowerCase();
