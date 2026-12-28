"""Commands: export, study, plan-size, route, serve."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)
DATA = Path("data")


@app.command()
def export(tripwire: Path, out: Path = DATA / "banking77.jsonl") -> None:
    """Copy recorded model answers out of a Tripwire database."""
    from .data import export as run

    typer.echo(f"{run(tripwire, out)} questions, wrote {out}")


@app.command()
def study(
    folder: Path = DATA,
    out: Path = Path("web/public/study.json"),
    runs: Annotated[int, typer.Option(help="Repeats behind every rate.")] = 400,
    workers: int = 6,
) -> None:
    """Run every experiment on the recorded answers. Takes a few minutes, no graphics card."""
    from .study import run

    r = run(folder, out, runs, workers)
    for a in r["answerers"]:
        typer.echo(f"{a['name']:<12} right {a['right']:.1%}")
    for m in r["methods"]:
        typer.echo(
            f"{m['route']:<12} limit {m['alpha']:.0%}  {m['method']:<21} "
            f"kept {m['kept']:.1%}  promise broken {m['broken']:.1%}"
        )
    for c in r["changes"]:
        after = "-" if c["error_after"] is None else f"{c['error_after']:.1%}"
        typer.echo(
            f"{c['change']:<36} {c['policy']:<21} error {after:>6}  wrong sent {c['wrong_sent']:>6}"
            f"  noticed {c['noticed']:.0%} after {c['delay']}  false alarms {c['false_alarms']:.0%}"
        )
    typer.echo(f"{r['seconds']} s, wrote {out}")


@app.command("plan-size")
def plan_size(
    limit: Annotated[float, typer.Option(help="Most errors allowed among kept answers.")] = 0.05,
    expected: Annotated[float, typer.Option(help="Error you expect among them.")] = 0.02,
    power: float = 0.8,
) -> None:
    """How many kept, labelled answers are needed before a promise is likely to pass."""
    from .certify import sample_size

    typer.echo(f"{sample_size(expected, limit, power=power)} kept answers with labels")


@app.command()
def serve(
    folder: Path = DATA,
    limit: Annotated[float, typer.Option(help="Most errors allowed among kept answers.")] = 0.1,
    log: Path = Path("runs/live.db"),
    port: int = 8804,
) -> None:
    """Answer or pass on questions, with the website, on this computer only."""
    import uvicorn

    from .data import Vectors, load
    from .router import Router
    from .server import create

    log.parent.mkdir(parents=True, exist_ok=True)
    router = Router(load(folder / "banking77.jsonl"), Vectors(folder / "vectors.npz"), limit, log)
    uvicorn.run(create(router, Path("web/dist")), host="127.0.0.1", port=port)


if __name__ == "__main__":
    app()
