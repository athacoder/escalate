import { useCallback, useEffect, useState } from "react";
import { pct, topic } from "./types";

interface Reply { id: number; text: string; answer: string; score: number; familiarity: number; kept: boolean; check: boolean; alarm: string; done?: string }
interface Status { state: string; seen: number; kept: number; labelled: number; relearned: number | null; needed: number; evidence: Record<string, number>; answers: string[] }

const TRY = ["My card still has not arrived", "Why was I charged for taking out cash?", "Can I pay my electricity bill with bitcoin?"];

/** The running router. The page also works as plain files, so its absence is not an error. */
export function Desk({ limit }: { limit: number }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [log, setLog] = useState<Reply[]>([]);
  const refresh = useCallback(() => {
    fetch("/api/status").then((r) => (r.ok ? r.json() : null)).then(setStatus, () => setStatus(null));
  }, []);
  useEffect(refresh, [refresh]);

  const post = async (path: string, body: object) => {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const got = await r.json();
    if (!r.ok) throw new Error(typeof got.detail === "string" ? got.detail : "That did not work");
    return got;
  };
  const send = async (message: string) => {
    if (!message.trim()) return;
    setBusy(true);
    setError("");
    try {
      const got = await post("/api/route", { text: message });
      setLog((l) => [{ ...got, text: message }, ...l].slice(0, 8));
      setText("");
      refresh();
    } catch (e) {
      setError((e as Error).message);
    }
    setBusy(false);
  };
  const teach = async (row: Reply, label: string) => {
    try {
      await post("/api/label", { id: row.id, label });
      setLog((l) => l.map((x) => (x.id === row.id ? { ...x, done: label } : x)));
      refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <section>
      <h2>Try a message</h2>
      {!status ? (
        <p className="text">The live router is not running. Start it with <code>escalate serve</code> and open the address it prints.</p>
      ) : (
        <>
          <form onSubmit={(e) => { e.preventDefault(); void send(text); }}>
            <label htmlFor="message">Message to the bank</label>
            <div>
              <input id="message" value={text} maxLength={2000} onChange={(e) => setText(e.target.value)} autoComplete="off" />
              <button type="submit" disabled={busy || !text.trim()}>{busy ? "Reading…" : "Send"}</button>
            </div>
          </form>
          <p className="tries">
            {TRY.map((t) => <button key={t} type="button" disabled={busy} onClick={() => void send(t)}>{t}</button>)}
          </p>
          {error && <p role="alert" className="bad">{error}</p>}
          <ul className="log">
            {log.map((r) => (
              <li key={r.id} className={r.kept ? "kept" : ""}>
                <p>{r.text}</p>
                <b>{r.kept ? topic(r.answer) : "Passed to a person"}</b>
                <small>
                  {r.kept ? "Answered" : `Best guess: ${topic(r.answer)}`}, {pct(r.score)} sure.
                  {r.check && " Picked at random for checking."}
                  {r.alarm && ` Alarm: ${r.alarm}.`}
                </small>
                {r.done ? <small>Labelled {topic(r.done)}.</small> : (
                  <select aria-label={`Right topic for: ${r.text}`} value="" onChange={(e) => void teach(r, e.target.value)}>
                    <option value="" disabled>What was it about?</option>
                    {status.answers.map((a) => <option key={a} value={a}>{topic(a)}</option>)}
                  </select>
                )}
              </li>
            ))}
          </ul>
          <p className="text">
            {status.seen} messages so far, {status.kept} answered, {status.labelled} labelled, at a {pct(limit)} limit.{" "}
            {status.state === "relearning"
              ? `An alarm rang, so everything goes to a person. ${status.relearned} of ${status.needed} labels collected for a new threshold.`
              : "No alarm."}
          </p>
        </>
      )}
    </section>
  );
}
