import { useEffect, useState } from "react";
import { Desk } from "./Desk";
import { Field } from "./Field";
import type { Study } from "./types";
import { pct } from "./types";
import { Weather } from "./Weather";

export function App() {
  const [study, setStudy] = useState<Study | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}study.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then(setStudy, () => setFailed(true));
  }, []);
  if (failed) return <p className="pad" role="alert">No results yet. Run: escalate study</p>;
  if (!study) return <p className="pad">Loading…</p>;
  const [classifier, small, large] = study.answerers;
  const broken = (route: string, method: string) =>
    study.methods.filter((m) => m.route === route && m.method === method);
  const names = [...new Set(study.methods.map((m) => m.method))];
  const what: Record<string, string> = {
    "planned order": "Used here: test thresholds one by one, in an order fixed beforehand, and stop at the first failure",
    "all at once": "Test every threshold and split the 5% between them",
    "picked on the sample": "Take the loosest threshold that looked good on the labelled messages",
    "wrong-and-kept bound": "Limit wrong answers as a share of all messages, not of the kept ones",
  };
  return (
    <>
      <Field study={study} />
      <main>
        <Weather study={study} />
        <Desk limit={study.limit} />
        <section>
          <h2>The small language model lost to a plain classifier</h2>
          <div className="race">
            {[
              [classifier!, `Word embeddings and logistic regression, trained on ${study.questions.trained_on} labelled messages, no graphics card`],
              [large!, "Qwen 2.5, 7 billion parameters, given the list of topics and some solved examples"],
              [small!, "Gemma 3, 4 billion parameters, given the same prompt"],
            ].map(([a, note]) => {
              const x = a as (typeof study.answerers)[number];
              return (
                <div key={x.name}>
                  <b>{pct(x.right)}</b>
                  <span className="bar"><i style={{ width: pct(x.right) }} /></span>
                  <p>{x.name === "classifier" ? "Classifier" : x.name === "large model" ? "Larger model" : "Small model"}. <span>{note as string}.</span></p>
                </div>
              );
            })}
          </div>
          <p className="text">
            Share right on the same {study.questions.world} bank messages, each with one of {study.questions.answers} possible
            topics. The larger model is no better than the small one, so passing hard messages up to it would gain nothing. They go to a person.
          </p>
        </section>
        <section>
          <h2>Common shortcuts break the promise</h2>
          <p className="text">
            Each method set a threshold {study.runs} times, from {study.labelled} fresh labelled messages each time. The promise may fail in at most 5% of tries, give or take the luck of the draw. Red is beyond that.
          </p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  {broken("classifier", names[0]!).map((m) => <th key={m.alpha} colSpan={2}>{pct(m.alpha)} limit</th>)}
                </tr>
                <tr className="sub">
                  <th />
                  {broken("classifier", names[0]!).flatMap((m) => [<th key={`b${m.alpha}`}>failed</th>, <th key={`k${m.alpha}`}>kept</th>])}
                </tr>
              </thead>
              <tbody>
                {names.map((name) => (
                  <tr key={name}>
                    <td>{what[name]}</td>
                    {broken("classifier", name).flatMap((m) => [
                      <td key={`b${m.alpha}`} className={m.broken > 0.05 + 2 * Math.sqrt((0.05 * 0.95) / study.runs) ? "bad" : ""}>{pct(m.broken)}</td>,
                      <td key={`k${m.alpha}`}>{pct(m.kept)}</td>,
                    ])}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>
    </>
  );
}
