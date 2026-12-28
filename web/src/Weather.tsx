import { useState } from "react";
import type { Study, Track } from "./types";
import { pct } from "./types";

const START = 500;
const SIZE = 40;
const FROM: Record<string, string> = {
  scores: "falling confidence",
  questions: "unfamiliar messages",
  errors: "checked answers",
};

export function Weather({ study }: { study: Study }) {
  const [at, setAt] = useState(1);
  const r = study.replays[at]!;
  const row = (policy: string) => study.changes.find((c) => c.change === r.change && c.policy === policy)!;
  const off = row("no monitor");
  const on = row("all three");
  return (
    <section>
      <h2>Then the messages change</h2>
      <p className="text">
        The promise holds only while new messages look like the checked ones. Three alarms watch for a change: confidence falls, messages
        look unfamiliar, or a random check of answers finds too many mistakes. After an alarm, everything goes to a person until 300 fresh
        labels set a new threshold.
      </p>
      <div className="tabs">
        {study.replays.map((x, i) => (
          <button key={x.change} type="button" aria-pressed={i === at} onClick={() => setAt(i)}>
            {x.change[0]!.toUpperCase() + x.change.slice(1)}
          </button>
        ))}
      </div>
      <Strip title="Without alarms" track={r["no monitor"]} change={at > 0} />
      <Strip title="With alarms" track={r["all three"]} change={at > 0} />
      <p className="key wide">
        <i className="k right" /> answered and right <i className="k wrong" /> answered and wrong <i className="k gone" /> passed to a person
      </p>
      <p className="text">
        One run of 2,000 messages, {SIZE} to a bar. Over {on.runs} runs, wrong answers after message {START} went from{" "}
        <b>{Math.round(off.wrong_sent)}</b> to <b>{Math.round(on.wrong_sent)}</b> per run.{" "}
        {at > 0
          ? `Without alarms ${pct(off.error_after ?? 0)} of the answers were wrong, against the promised ${pct(study.limit)}. An alarm rang in ${pct(on.noticed)} of runs, usually after about ${Math.round(on.delay ?? 0)} messages.`
          : `A false alarm rang before message ${START} in ${pct(on.false_alarms)} of runs. The design allows 5% however long it runs.`}
      </p>
    </section>
  );
}

function Strip({ title, track, change }: { title: string; track: Track; change: boolean }) {
  const bins = [];
  for (let i = 0; i < track.what.length; i += SIZE) {
    const part = track.what.slice(i, i + SIZE);
    const count = (c: string) => part.split(c).length - 1;
    bins.push({ right: count("1"), wrong: count("2") });
  }
  const total = track.what.length;
  return (
    <figure className="strip">
      <figcaption>{title}</figcaption>
      <div className="bars">
        {bins.map((b, i) => (
          <span key={i} title={`Messages ${i * SIZE + 1} to ${(i + 1) * SIZE}: ${b.right} right, ${b.wrong} wrong, ${SIZE - b.right - b.wrong} passed on`}>
            <i className="wrong" style={{ height: `${(b.wrong / SIZE) * 100}%` }} />
            <i className="right" style={{ height: `${(b.right / SIZE) * 100}%` }} />
          </span>
        ))}
        {change && <em style={{ left: `${(START / total) * 100}%` }}>Messages change</em>}
        {track.alarms.map(([t, from], i) => (
          <em key={t} className={`alarm ${i % 2 ? "low" : ""}`} style={{ left: `${(t / total) * 100}%` }}>Alarm: {FROM[from]}</em>
        ))}
      </div>
    </figure>
  );
}
