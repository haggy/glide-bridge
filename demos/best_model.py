#!/usr/bin/env python3
"""Track the best affordance model in ``demos/README.md`` and upload it to Google Drive.

The README's "Best affordance model" section (between the
``<!-- best_model.py: begin/end -->`` comments) names the current best run, its
metrics, a ranking of every run in ``data/runs/``, and where it is on Drive.

Examples
--------
::

    uv run python demos/best_model.py                  # refresh the section; print the ranking
    uv run python demos/best_model.py --set auto       # point at the top-ranked run
    uv run python demos/best_model.py --set 2026-11-28_with_1125
    uv run python demos/best_model.py --upload         # upload the pointed run to Drive
    uv run python demos/best_model.py --upload --dry-run
    uv run python demos/best_model.py setup            # once: rclone remote with write access
    uv run python demos/best_model.py --download       # fetch Drive's current best into data/runs/
    uv run python demos/best_model.py --download 2026-11-28_with_1125   # a specific run

Notes
-----
Ranking: each run's epoch with the lowest ``eval_loss`` (the one saved as ``best.pt``),
scored by ``eval_loss / eval_zero_loss``: the loss relative to predicting all zeros on that
run's own evaluation set, so runs evaluated on different recordings stay roughly
comparable. Lower is better; ties go to higher ``peak_hit``. Runs whose ``log.csv`` lacks
``peak_hit`` are listed but never chosen by ``--set auto``. The comparison is fair, not
strict: a strict one evaluates both checkpoints on the same held-out bag.

Upload: ``rclone copy`` of ``best.pt``, ``log.csv``, ``curves.png``, ``preview_best*.png``
and a generated ``model_card.json`` (run, best epoch, metrics, sha256, git commit, date)
into ``<Drive folder>/<run>/``. rclone skips files already there with the same size and
modification time, so re-running is cheap. It needs a remote with write scope
(``GLIDE_RCLONE_RW_REMOTE``, default ``glide_gdrive_rw``, scope ``drive``); the bag remote
``glide_gdrive`` is read-only. Drive folder: ``GLIDE_MODELS_FOLDER`` (default "models" in the
project Data folder).

Upload also writes ``BEST.json`` at the root of the Drive folder (the model card of the
uploaded run), so "the latest best" is defined on Drive itself, independent of whether a
machine's README is up to date. Download reads that pointer with the read-only bag remote
(``GLIDE_RCLONE_REMOTE``, default ``glide_gdrive``, created by ``./fetch_bags.sh setup``;
falls back to the write remote), copies ``<run>/`` into ``data/runs/<run>/`` (unchanged
files are skipped), and checks ``best.pt`` against the card's sha256. It doesn't edit the
README; run the script without options afterwards to re-rank including the new run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Sequence

from readme_sections import README, read_section, write_section

OWNER: str = "best_model.py"
RUNS_DIR: Path = Path("data/runs")
MODELS_FOLDER: str = os.environ.get("GLIDE_MODELS_FOLDER", "1_8BxFjjM9oYaHT2CeIkn3-Oi02rFBK4L")
RW_REMOTE: str = os.environ.get("GLIDE_RCLONE_RW_REMOTE", "glide_gdrive_rw")
RO_REMOTE: str = os.environ.get("GLIDE_RCLONE_REMOTE", "glide_gdrive")
POINTER: str = "BEST.json"
UPLOAD_GLOBS: tuple[str, ...] = ("best.pt", "log.csv", "curves.png", "preview_best*.png",
                                 "model_card.json")
TODO: str = "TODO"


@dataclass
class RunScore:
    """One training run, scored at its best (lowest ``eval_loss``) epoch."""

    name: str
    epoch: int
    epochs: int
    eval_loss: float
    zero_loss: float
    peak_hit: float | None
    warm_iou: float | None
    empty_peak: float | None
    ckpt_mb: float

    @property
    def ratio(self) -> float:
        """``eval_loss / eval_zero_loss`` (lower is better)."""
        return self.eval_loss / self.zero_loss if self.zero_loss > 0 else float("inf")

    @property
    def rankable(self) -> bool:
        """Whether the run logged the newer metrics (``peak_hit``)."""
        return self.peak_hit is not None


def score_runs(runs_dir: Path = RUNS_DIR) -> list[RunScore]:
    """Score every ``runs_dir/*/`` with a ``log.csv`` and ``best.pt``, best first."""
    def opt(row: dict[str, str], k: str) -> float | None:
        return float(row[k]) if row.get(k) not in (None, "") else None

    out: list[RunScore] = []
    for d in sorted(runs_dir.iterdir()):
        log, ckpt = d / "log.csv", d / "best.pt"
        if not (log.exists() and ckpt.exists()):
            continue
        rows = list(csv.DictReader(log.open()))
        if not rows:
            continue
        b = min(rows, key=lambda r: float(r["eval_loss"]))
        out.append(RunScore(d.name, int(b["epoch"]), len(rows), float(b["eval_loss"]),
                            float(b["eval_zero_loss"]), opt(b, "peak_hit"), opt(b, "warm_iou"),
                            opt(b, "empty_peak"), ckpt.stat().st_size / 1e6))
    return sorted(out, key=lambda s: (not s.rankable, s.ratio, -(s.peak_hit or 0.0)))


def read_state(section: str) -> dict[str, str]:
    """Hand-kept fields from the current section: run, notes, drive, uploaded."""
    state: dict[str, str] = {}
    for key, label in (("run", "Run"), ("notes", "Notes"), ("drive", "Drive"),
                       ("uploaded", "Uploaded")):
        if m := re.search(rf"^- \*\*{label}:\*\* (.*)$", section, re.M):
            state[key] = m.group(1).strip().strip("`")
    return state


def sha256(path: Path) -> str:
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render(scores: list[RunScore], state: dict[str, str]) -> str:
    """Markdown for the README section."""
    def f(v: float | None) -> str:
        return "—" if v is None else f"{v:.2f}"

    by_name = {s.name: s for s in scores}
    run = state.get("run", "")
    lines = ["## Best affordance model", ""]
    if run in by_name:
        s = by_name[run]
        lines += [
            f"- **Run:** `{run}`",
            f"- **Checkpoint:** `data/runs/{run}/best.pt` ({s.ckpt_mb:.0f} MB), epoch "
            f"{s.epoch} of {s.epochs}",
            f"- **Metrics at that epoch:** loss vs zero baseline {s.ratio:.2f} "
            f"(eval_loss {s.eval_loss:.4f} / {s.zero_loss:.4f}), peak hit {f(s.peak_hit)}, "
            f"warm IoU {f(s.warm_iou)}, empty peak {f(s.empty_peak)}",
            f"- **Notes:** {state.get('notes', TODO)}",
            f"- **Drive:** {state.get('drive', 'not uploaded')}",
            f"- **Uploaded:** {state.get('uploaded', '—')}",
        ]
    else:
        lines += [f"- **Run:** `{run or TODO}` (not found in `{RUNS_DIR}`; pick one with "
                  "`--set`)"]
    lines += [
        "",
        "Use it with `AFFORDANCE_CKPT=data/runs/<run>/best.pt ./demos/stream_demo.sh ...` or "
        "`--affordance data/runs/<run>/best.pt`; without one, the viewer loads the newest "
        "`best.pt`, which may not be this one.",
        "",
        "Generated by `uv run python demos/best_model.py`; change the pointer with `--set RUN` "
        "(or `--set auto`), upload with `--upload`. **Notes** is hand-written and kept.",
        "",
        "### All runs",
        "",
        "Scored at each run's lowest `eval_loss` epoch (the saved `best.pt`). Loss vs zero = "
        "eval_loss / all-zeros loss on that run's own evaluation set (lower is better); peak "
        "hit = share of evaluation frames whose predicted peak lands on a seat. Evaluation "
        "sets differ between runs, so this ranking is fair, not strict.",
        "",
        "| Run | Best epoch | Loss vs zero | Peak hit | Warm IoU | Empty peak | best.pt |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scores:
        name = f"**`{s.name}`**" if s.name == run else f"`{s.name}`"
        lines.append(f"| {name} | {s.epoch} / {s.epochs} | {s.ratio:.2f} | {f(s.peak_hit)} | "
                     f"{f(s.warm_iou)} | {f(s.empty_peak)} | {s.ckpt_mb:.0f} MB |")
    return "\n".join(lines) + "\n"


def rclone() -> str:
    """Path of the rclone binary (PATH, then ``~/.local/bin``)."""
    exe = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
    if not Path(exe).exists():
        sys.exit("rclone not found; install it to ~/.local/bin (see fetch_bags.sh)")
    return exe


def have_remote(exe: str, remote: str = RW_REMOTE) -> bool:
    """Whether ``remote`` (default: the write-scope one) is configured."""
    out = subprocess.run([exe, "listremotes"], capture_output=True, text=True, check=True)
    return f"{remote}:" in out.stdout.split()


def setup() -> int:
    """Create (or re-authorise) the write-scope rclone remote. Opens a browser.

    Notes
    -----
    rclone prints the finished config, OAuth token included, to stdout; that is discarded
    so the refresh token doesn't end up in terminal scrollback or session logs. Its
    progress messages (auth URL) go to stderr and still show.
    """
    exe = rclone()
    if have_remote(exe):
        print(f"remote '{RW_REMOTE}' exists; re-authorising", flush=True)
        subprocess.run([exe, "config", "reconnect", f"{RW_REMOTE}:"], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        print("A browser window will open; sign in with the account that owns the models folder.",
              flush=True)
        subprocess.run([exe, "config", "create", RW_REMOTE, "drive", "scope=drive"], check=True,
                       stdout=subprocess.DEVNULL)
    subprocess.run([exe, "lsd", f"{RW_REMOTE}:", "--drive-root-folder-id", MODELS_FOLDER],
                   check=True)
    print(f"ok: '{RW_REMOTE}' can see the models folder")
    return 0


def write_card(run_dir: Path, s: RunScore) -> str:
    """Write ``model_card.json`` next to the checkpoint; returns the checkpoint sha256."""
    digest = sha256(run_dir / "best.pt")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    card = {"run": s.name, "checkpoint": "best.pt", "sha256": digest, "best_epoch": s.epoch,
            "epochs": s.epochs, "eval_loss": s.eval_loss, "eval_zero_loss": s.zero_loss,
            "loss_vs_zero": round(s.ratio, 4), "peak_hit": s.peak_hit, "warm_iou": s.warm_iou,
            "empty_peak": s.empty_peak, "git_commit": commit,
            "uploaded": date.today().isoformat(),
            "load": "HeatmapPredictor(Path('best.pt')) from src.model.infer"}
    (run_dir / "model_card.json").write_text(json.dumps(card, indent=1) + "\n")
    return digest


def upload(s: RunScore, dry_run: bool) -> tuple[str, str]:
    """Copy the run's files to ``<models folder>/<run>/``; returns (drive link, uploaded line)."""
    exe = rclone()
    if not have_remote(exe):
        sys.exit(f"no rclone remote '{RW_REMOTE}' (write access); run once:\n"
                 "  uv run python demos/best_model.py setup")
    run_dir = RUNS_DIR / s.name
    digest = write_card(run_dir, s)
    files = sorted({p.name for g in UPLOAD_GLOBS for p in run_dir.glob(g)})
    root = ["--drive-root-folder-id", MODELS_FOLDER]
    cmd = [exe, "copy", str(run_dir), f"{RW_REMOTE}:{s.name}", *root, "--progress",
           *[a for name in files for a in ("--include", name)]]
    if dry_run:
        cmd.append("--dry-run")
    print(f"uploading {', '.join(files)} -> Drive models/{s.name}/")
    subprocess.run(cmd, check=True)
    if dry_run:
        return "not uploaded", "—"
    subprocess.run([exe, "copyto", str(run_dir / "model_card.json"), f"{RW_REMOTE}:{POINTER}",
                    *root], check=True)
    print(f"Drive models/{POINTER} -> {s.name}")
    dirs = json.loads(subprocess.run([exe, "lsjson", f"{RW_REMOTE}:", *root, "--dirs-only"],
                                     capture_output=True, text=True, check=True).stdout)
    folder_id = next((d["ID"] for d in dirs if d["Name"] == s.name), MODELS_FOLDER)
    link = f"[models/{s.name}](https://drive.google.com/drive/folders/{folder_id})"
    return link, f"{date.today().isoformat()}, sha256 `{digest[:12]}`"


def download(run: str | None) -> int:
    """Fetch a run (default: Drive's ``BEST.json`` pointer) into ``data/runs/<run>/``.

    Parameters
    ----------
    run : str, optional
        Run folder name on Drive; None follows ``BEST.json``.

    Returns
    -------
    int
        0 on success, 1 if the checkpoint's sha256 doesn't match the model card.
    """
    exe = rclone()
    remote = next((r for r in (RO_REMOTE, RW_REMOTE) if have_remote(exe, r)), None)
    if remote is None:
        sys.exit(f"no rclone remote '{RO_REMOTE}' or '{RW_REMOTE}'; run once: ./fetch_bags.sh setup")
    root = ["--drive-root-folder-id", MODELS_FOLDER]
    card: dict[str, object] = {}
    if run is None:
        out = subprocess.run([exe, "cat", f"{remote}:{POINTER}", *root], capture_output=True,
                             text=True)
        if out.returncode != 0 or not out.stdout.strip():
            sys.exit(f"no {POINTER} in the Drive models folder; upload a model first, or "
                     "pass a run name")
        card = json.loads(out.stdout)
        run = str(card["run"])
        print(f"Drive best: {run} (uploaded {card.get('uploaded')}, loss vs zero "
              f"{card.get('loss_vs_zero')}, peak hit {card.get('peak_hit')})")
    dest = RUNS_DIR / run
    subprocess.run([exe, "copy", f"{remote}:{run}", str(dest), *root, "--progress"], check=True)
    if not (dest / "best.pt").exists():
        sys.exit(f"Drive models/{run}/ has no best.pt")
    if not card and (dest / "model_card.json").exists():
        card = json.loads((dest / "model_card.json").read_text())
    want = str(card.get("sha256", ""))
    got = sha256(dest / "best.pt")
    if want and got != want:
        print(f"sha256 mismatch for {dest / 'best.pt'}: {got[:12]} != card {want[:12]}")
        return 1
    print(f"ok: {dest / 'best.pt'}" + (f" (sha256 {got[:12]} matches the card)" if want else ""))
    print(f"use: AFFORDANCE_CKPT={dest / 'best.pt'} ./demos/stream_demo.sh BAG")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Refresh the README section; optionally repoint it and upload the run."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", nargs="?", choices=["setup"], help="setup: create the rclone remote")
    p.add_argument("--set", metavar="RUN", help="run folder name to mark as best, or 'auto'")
    p.add_argument("--upload", action="store_true", help="upload the best run to Drive")
    p.add_argument("--dry-run", action="store_true", help="with --upload: show, don't copy")
    p.add_argument("--download", nargs="?", const="", metavar="RUN",
                   help="fetch Drive's current best (or RUN) into data/runs/; no README edits")
    args = p.parse_args(argv)
    if args.command == "setup":
        return setup()
    if args.download is not None:
        return download(args.download or None)

    scores = score_runs()
    if not scores:
        sys.exit(f"no runs with log.csv + best.pt under {RUNS_DIR}")
    by_name = {s.name: s for s in scores}
    state = read_state(read_section(OWNER))
    if args.set:
        new = next(s.name for s in scores if s.rankable) if args.set == "auto" else args.set
        if new not in by_name:
            sys.exit(f"no run '{new}' in {RUNS_DIR} (have: {', '.join(by_name)})")
        if new != state.get("run"):
            state = {"run": new}                 # notes/drive/upload belonged to the old run
    if "run" not in state:
        state["run"] = next(s.name for s in scores if s.rankable)

    for s in scores:
        mark = "*" if s.name == state["run"] else " "
        print(f"{mark} {s.name:38s} loss/zero {s.ratio:.2f}  peak_hit "
              f"{'-' if s.peak_hit is None else f'{s.peak_hit:.2f}'}")
    top = next((s.name for s in scores if s.rankable), None)
    if top and top != state["run"]:
        print(f"note: top-ranked is {top}; switch with --set auto")

    if args.upload:
        if state["run"] not in by_name:
            sys.exit(f"best run '{state['run']}' not found in {RUNS_DIR}")
        link, uploaded = upload(by_name[state["run"]], args.dry_run)
        if not args.dry_run:
            state["drive"], state["uploaded"] = link, uploaded
    write_section(OWNER, render(scores, state))
    print(f"wrote {README} ({OWNER} section): best = {state['run']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
