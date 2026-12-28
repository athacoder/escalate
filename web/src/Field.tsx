import { useEffect, useMemo, useRef, useState } from "react";
import type { Study } from "./types";
import { pct, topic } from "./types";

/** Every message as one dot, surest first. The line is where answering stops. */
export function Field({ study }: { study: Study }) {
  const limits = useMemo(() => [...new Set(study.dial.map((d) => d.limit))], [study]);
  const sizes = useMemo(() => [...new Set(study.dial.map((d) => d.labelled))], [study]);
  const [limit, setLimit] = useState(study.limit);
  const [labelled, setLabelled] = useState(study.labelled);
  const [at, setAt] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(0);
  const dial = study.dial.find((d) => d.limit === limit && d.labelled === labelled)!;
  const n = study.world.length;
  const t = dial.example.threshold;
  const kept = t === null ? 0 : study.world.filter((w) => w[0] >= t).length;
  const wrong = study.world.slice(0, kept).filter((w) => w[2] !== w[3]).length;
  const all = useMemo(() => study.world.filter((w) => w[2] !== w[3]).length, [study]);

  // Columns are filled top to bottom, so reading left to right goes from sure to unsure.
  const rows = width < 640 ? 25 : 15;
  const cols = Math.ceil(n / rows);
  const cell = width / cols;

  useEffect(() => {
    const watch = new ResizeObserver(([e]) => setWidth(e!.contentRect.width));
    watch.observe(box.current!);
    return () => watch.disconnect();
  }, []);

  useEffect(() => {
    const c = canvas.current!;
    if (!width) return;
    const scale = window.devicePixelRatio || 1;
    c.width = width * scale;
    c.height = rows * cell * scale;
    const g = c.getContext("2d")!;
    g.scale(scale, scale);
    study.world.forEach((w, i) => {
      const x = (Math.floor(i / rows) + 0.5) * cell;
      const y = ((i % rows) + 0.5) * cell;
      const bad = w[2] !== w[3];
      const inside = i < kept;
      g.globalAlpha = inside ? 1 : 0.42;
      g.fillStyle = bad ? "#1c0b05" : "#ffffff";
      g.beginPath();
      if (bad) g.rect(x - cell * 0.36, y - cell * 0.36, cell * 0.72, cell * 0.72);
      else g.arc(x, y, cell * (inside ? 0.4 : 0.26), 0, 7);
      g.fill();
      if (i === at) {
        g.globalAlpha = 1;
        g.lineWidth = 2.5;
        g.strokeStyle = "#1c0b05";
        g.strokeRect(x - cell / 2, y - cell / 2, cell, cell);
      }
    });
  }, [study, kept, at, width, cell, rows]);

  const point = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const i = Math.floor((e.clientX - r.left) / cell) * rows + Math.floor((e.clientY - r.top) / cell);
    setAt(i >= 0 && i < n ? i : null);
  };
  const seen = at === null ? null : study.world[at]!;

  return (
    <header>
      <p className="brand">Escalate</p>
      <h1>{kept ? `${pct(kept / n)} answered, ${pct(wrong / kept)} of those wrong` : "Too few labels to promise that"}</h1>
      <p className="lead">
        A bank gets {n} messages. The program answers only where it can promise, with 95% confidence, that at most{" "}
        <b>{pct(limit)}</b> of its answers are wrong. The rest go to a person.
      </p>
      <div className="dials">
        <label htmlFor="limit">
          Most wrong answers allowed: <b>{pct(limit)}</b>
          <input id="limit" type="range" min={0} max={limits.length - 1} value={limits.indexOf(limit)} onChange={(e) => setLimit(limits[Number(e.target.value)]!)} />
        </label>
        <fieldset>
          <legend>Messages checked by hand beforehand</legend>
          {sizes.map((s) => (
            <button key={s} type="button" aria-pressed={s === labelled} onClick={() => setLabelled(s)}>{s}</button>
          ))}
        </fieldset>
      </div>
      <div className="field" ref={box}>
        <canvas
          ref={canvas}
          style={{ height: rows * cell }}
          role="img"
          aria-label={`${n} messages from surest to least sure. ${kept} answered, ${wrong} of them wrong. ${n - kept} passed to a person.`}
          onPointerMove={point}
          onPointerDown={point}
        />
        {width > 0 && <i className="line" style={{ left: Math.ceil(kept / rows) * cell }} />}
      </div>
      <div className="ends">
        <span>Surest</span>
        <span className="key"><i className="dot" /> right <i className="sq" /> wrong</span>
        <span>Least sure</span>
      </div>
      <p className="seen" aria-live="polite">
        {seen ? (
          <>
            “{seen[1]}” The program says <b>{topic(seen[2])}</b>
            {seen[2] === seen[3] ? ", which is right" : <>, but it is <b>{topic(seen[3])}</b></>}. {at! < kept ? "Answered" : "Passed to a person"}.
          </>
        ) : (
          <>
            Answering everything would be wrong {pct(all / n)} of the time. Over {study.runs} tries with this setting, the program kept {pct(dial.kept)} on
            average and broke its promise {dial.broken ? `in ${pct(dial.broken)} of them` : "in none"}. Point at a dot to read the message.
          </>
        )}
      </p>
    </header>
  );
}
