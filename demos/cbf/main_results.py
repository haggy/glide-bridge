#!/usr/bin/env python3
"""Produce every figure and table of the ME 570 paper from the exported Glide frames.

This is the ZIP's ``main_results.py``: it needs only numpy, matplotlib and OpenCV, plus
the frames in ``data/cbf_frames/`` (exported from the robot's bags by
``demos/cbf/export_frames.py``, which is not needed here). Each figure is a vector PDF
made at its final size for the IEEE conference template (``\\includegraphics`` without
``width=``); multi-panel figures are separate PDFs per panel, for ``\\subfloat``.

Run (from the repo root, or the ZIP's root)::

    uv run python demos/cbf/main_results.py              # repo
    python main_results.py                               # unpacked ZIP
    python main_results.py --out figures --max-frames 20 # quick check

Outputs in ``--out`` (default ``figures/`` next to ``data/``):

- ``fig_pipeline_camera.pdf``, ``fig_pipeline_plan.pdf``, ``fig_pipeline_zoom.pdf``:
  one frame end to end: color + heatmap; costmap with seat cells, goal region, ``h = 0``,
  CBF-RRT tree and the path (the chosen branch); the same zoomed on the robot.
- ``fig_legend.pdf``: the legend of the costmap panels (text width).
- ``fig_seeds_0.pdf`` .. ``fig_seeds_2.pdf``: the same frame planned with three seeds.
- ``fig_sequence.pdf``: yaw rate and speed (nominal vs filtered) and clearance over a
  whole bag.
- ``fig_approach_ok.pdf``, ``fig_approach_fail.pdf``: approach problems (start pose
  :data:`APPROACH_LEAD_S` before the seat frame) from the hallway bag, one solved and one
  not, with the person's actual walk.
- ``fig_approach_lead.pdf``: approach success rate and path length vs the lead time.
- ``table_scenes.tex`` (booktabs): per-scene success rate, planning time, path length,
  clearance and clearance stops, one block for plans from the current pose and one for
  approach problems (one table in the paper instead of two).
- ``metrics.csv``, ``approach.csv``: the same numbers, one file per kind of problem.
- ``table_filters.tex`` and ``filters.csv``: No-Op vs CBF, all scenes pooled, for both
  kinds of problem (success, time, length, clearance, clearance stops, braking).
- ``fig_cbf_sweep.pdf``: approach success, clearance stops and braking vs the CBF's
  look-ahead ``l`` for three gains ``alpha``, with the No-Op baseline.
- ``results.json``: every number quoted in captions/text (chosen frame, seeds, totals).

Notes
-----
Randomness is fixed (RRT seed 0 unless stated), so reruns give the same figures except
for timings, which depend on the machine. The figures use the CBF
(:class:`src.planner_cbf.safety.LookaheadCBF`, default parameters) unless ``--filter
noop``; the No-Op filter (:class:`src.planner_cbf.safety.NoOpFilter`) is the baseline
of the comparison table and the sweep.

The planning runs are spread over ``--jobs`` processes (default: half the CPU threads),
so the timings are measured with other runs in parallel; ``--jobs 1`` for clean timings.
"""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path


def _find_root() -> Path:
    """The folder holding ``src/planner_cbf`` (repo root, or the ZIP root)."""
    here = Path(__file__).resolve().parent
    for d in (here, *here.parents):
        if (d / "src" / "planner_cbf").is_dir():
            return d
    raise SystemExit("can't find src/planner_cbf above " + str(here))


ROOT: Path = _find_root()
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.planner_cbf import paper_style  # noqa: E402
from src.planner_cbf.evaluate import (APPROACH_LEAD_S, Approach, FrameResult,  # noqa: E402
                                      FrameSet, approach_problems, load_frames,
                                      plan_approach, plan_frame, run_approaches,
                                      run_sequence, summarize)
from src.planner_cbf.glide_model import GlideLimits  # noqa: E402
from src.planner_cbf.plot import (BRANCH_COLOR, GOAL_RGB, ROBOT_COLOR, SEAT_RGB,  # noqa: E402
                                  TREE_COLOR, UNSAFE_COLOR, WALKED_COLOR,
                                  HistoryPoint, draw_history, draw_plan, draw_walked)
from src.planner_cbf.rrt import RRTParams  # noqa: E402
from src.planner_cbf.safety import FILTERS, make_filter  # noqa: E402

FRAMES_DIR: Path = ROOT / "data" / "cbf_frames"
# Scene names for tables (bag -> label), in table order.
SCENES: dict[str, str] = {
    "rosbag2_alpha_033_2026-11-25_23-29-23": "Classroom",
    "rosbag2_alpha_033_2026-11-25_23-26-22": "Hallways, atrium, cafe",
    "rosbag2_alpha_033_2026-11-21_08-29-39": "Lounge / cafe (day)",
    "rosbag2_alpha_033_2026-11-22_04-59-27": "Atrium lounge (night)",
}
# The paper's one scene for every example figure (the table still covers all scenes).
EXAMPLE_BAG: str = "rosbag2_alpha_033_2026-11-25_23-26-22"   # hallways, atrium, cafe
# Pinned by hand: the automatic pick (pick_example) chose frame 149, whose "seat" is a
# staircase the affordance model marks sittable. 192 = atrium armchairs. None re-picks.
EXAMPLE_FRAME: int | None = 192
SEQUENCE_BAG: str = EXAMPLE_BAG
SEEDS: tuple[int, ...] = (0, 1, 2)
ZOOM_M: float = 2.5                  # half-width of the zoomed panel, m
EXAMPLE_LENGTH_M: tuple[float, float] = (1.5, 5.0)   # path length range for the example, m
# Approach problems (plan from the pose APPROACH_LEAD_S earlier; see evaluate.py).
APPROACH_BAG: str = EXAMPLE_BAG
# (start frame, goal frame) of the two approach panels; None picks them (pin once cited).
APPROACH_OK: tuple[int, int] | None = (183, 192)     # to the example frame's armchairs
APPROACH_FAIL: tuple[int, int] | None = (158, 166)   # armchairs behind a narrow turn
APPROACH_LENGTH_M: tuple[float, float] = (3.0, 5.0)  # path length range for the ok example, m
LEADS_S: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)    # lead-time sweep, s
SCENE_COLORS: tuple[str, ...] = ("#2f6fd6", "#e8871e", "#2ca02c", "#8e44ad")  # SCENES order
# CBF parameter sweep (approach problems; kappa at its default).
SWEEP_L_M: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5)   # look-ahead l, m
SWEEP_ALPHA: tuple[float, ...] = (0.5, 1.0, 2.0)            # class-K gain, 1/s
ALPHA_COLORS: tuple[str, ...] = ("#2f6fd6", "#e8871e", "#2ca02c")
BASELINE: str = "noop"


# --- planning runs, in worker processes -----------------------------------------------

# A job: (bag folder, max frames or None, "current" | "approach", lead s, filter, params).
Job = tuple[str, "int | None", str, float, str, tuple[tuple[str, float], ...]]
_FRAMES: dict[tuple[str, int | None], FrameSet] = {}


def _frames(folder: str, max_frames: int | None) -> FrameSet:
    """Frames of a bag (cached per process), cut to ``max_frames``."""
    key = (folder, max_frames)
    if key not in _FRAMES:
        fs = load_frames(Path(folder))
        if max_frames is not None:
            n = max_frames
            fs = replace(fs, t=fs.t[:n], occupancy=fs.occupancy[:n], origin=fs.origin[:n],
                         pose=fs.pose[:n], speed=fs.speed[:n])
        _FRAMES[key] = fs
    return _FRAMES[key]


def _run(job: Job) -> list[FrameResult]:
    """Plan one bag with one filter: current-pose frames or approach problems."""
    folder, max_frames, kind, lead, name, params = job
    fs = _frames(folder, max_frames)
    safety = make_filter(name, **dict(params))
    if kind == "current":
        return run_sequence(fs, safety, GlideLimits(), RRTParams())
    return run_approaches(fs, safety, GlideLimits(), RRTParams(), lead)


def run_jobs(jobs: list[Job], n_proc: int) -> list[list[FrameResult]]:
    """:func:`_run` on every job, in ``n_proc`` processes (results in job order)."""
    if n_proc <= 1:
        return [_run(j) for j in jobs]
    with ProcessPoolExecutor(n_proc) as ex:
        return list(ex.map(_run, jobs))


def pick_example(fs: FrameSet, results: list[FrameResult]) -> int:
    """Frame for the pipeline figure: a typical, well-mapped successful plan.

    Among successful frames whose path stays outside the buffer and has a length in
    :data:`EXAMPLE_LENGTH_M`, the one whose costmap has the most known (not -1) cells;
    the first frame if none qualifies.

    Notes
    -----
    Deterministic given the frames and the planner; pin :data:`EXAMPLE_FRAME` once the
    paper's text refers to the frame, so later planner changes don't move it. Early
    frames of a bag have mostly unknown costmaps, where unknown-as-free lets the tree
    wander (the longest paths are loops through unknown space).
    """
    lo, hi = EXAMPLE_LENGTH_M
    ok = [r for r in results if r.success and r.min_h >= 0 and lo <= r.length_m <= hi]
    if not ok:
        return 0
    return max(ok, key=lambda r: int((fs.occupancy[r.index] != -1).sum())).index


def fig_pipeline(fs: FrameSet, i: int, out: Path, safety_name: str) -> dict[str, object]:
    """Camera + heatmap, plan, and zoomed plan of one frame (three PDFs)."""
    rgb = cv2.cvtColor(cv2.imread(str(fs.overlay_path(i))), cv2.COLOR_BGR2RGB)
    w = 3.0
    fig, ax = plt.subplots(figsize=(w, w * rgb.shape[0] / rgb.shape[1]))
    ax.imshow(rgb)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    paper_style.save(fig, out / "fig_pipeline_camera")
    plt.close(fig)
    p = plan_frame(fs, i, make_filter(safety_name))
    for stem, view in (("fig_pipeline_plan", None), ("fig_pipeline_zoom", ZOOM_M)):
        fig, ax = plt.subplots(figsize=(2.05, 2.05))
        draw_plan(ax, p, title="", view_m=view, lw=paper_style.LW, labels=view is None)
        paper_style.save(fig, out / stem)
        plt.close(fig)
    return {"bag": fs.name, "frame": i, "t_s": round(float(fs.t[i]), 2),
            "speed_mps": round(float(fs.speed[i]), 2), "nodes": len(p.rrt.tree.states),
            "iterations": p.rrt.iterations, "path_m": round(p.path_length, 2),
            "min_h_m": round(p.path_min_h, 3), "seat_cells": int(p.seats.sum()),
            "goal_cells": int(p.goals.sum())}


def fig_legend(out: Path) -> None:
    """Legend strip for the costmap panels (text width)."""
    handles = [
        Patch(color=SEAT_RGB, label="seat cells"),
        Patch(color=0.55 * np.ones(3) + 0.45 * np.array(GOAL_RGB), label="goal region"),
        Patch(color=(0.12, 0.12, 0.12), label="obstacle"),
        Patch(color=(0.86, 0.86, 0.86), label="unknown"),
        Line2D([], [], color=UNSAFE_COLOR, ls="--", lw=1, label="$h=0$"),
        Line2D([], [], color=TREE_COLOR, lw=0.8, label="tree"),
        Line2D([], [], color=BRANCH_COLOR, lw=1, marker="o", ms=2.5, label="path (branch)"),
        Line2D([], [], color=ROBOT_COLOR, marker="o", mfc="none", ls="", ms=5, label="robot"),
        Line2D([], [], color=WALKED_COLOR, ls=(0, (3, 2)), lw=1, marker="*", ms=5,
               label="walked"),
    ]
    fig = plt.figure(figsize=(paper_style.TEXT_IN, 0.25))
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False,
               handlelength=1.6, columnspacing=0.8)
    paper_style.save(fig, out / "fig_legend")
    plt.close(fig)


def fig_seeds(fs: FrameSet, i: int, out: Path, safety_name: str) -> list[dict[str, object]]:
    """The example frame planned with each of :data:`SEEDS` (one PDF each)."""
    rows: list[dict[str, object]] = []
    for s in SEEDS:
        p = plan_frame(fs, i, make_filter(safety_name), params=replace(RRTParams(), seed=s))
        fig, ax = plt.subplots(figsize=(2.3, 2.3))
        draw_plan(ax, p, title="", view_m=ZOOM_M, lw=paper_style.LW, labels=False)
        paper_style.save(fig, out / f"fig_seeds_{s}")
        plt.close(fig)
        rows.append({"seed": s, "success": p.rrt.success, "nodes": len(p.rrt.tree.states),
                     "iterations": p.rrt.iterations, "path_m": round(p.path_length, 2),
                     "min_h_m": round(p.path_min_h, 3)})
    return rows


def fig_sequence(results: list[FrameResult], out: Path) -> None:
    """Yaw rate and clearance over one bag (column width)."""
    # Frames without a goal or a path have no command: NaN breaks the lines there.
    nan = float("nan")
    hist = [HistoryPoint(r.t, r.omega_nom if r.success else nan,
                         r.omega_safe if r.success else nan, r.h_robot, r.min_h, r.success,
                         r.speed if r.success else nan, r.v_safe if r.success else nan)
            for r in results]
    fig, (ax_w, ax_v, ax_h) = plt.subplots(3, 1, figsize=(paper_style.COLUMN_IN, 3.4),
                                           sharex=True)
    draw_history(ax_w, ax_h, hist, window_s=None, lw=paper_style.LW, title=False, ax_v=ax_v,
                 v_max=GlideLimits().v_max)
    ax_w.set_xlabel("")
    ax_v.set_xlabel("")
    for a in (ax_w, ax_v, ax_h):
        a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
                 borderaxespad=0.1, handlelength=1.8)
    fig.align_ylabels([ax_w, ax_v, ax_h])
    fig.tight_layout(h_pad=0.4)
    paper_style.save(fig, out / "fig_sequence")
    plt.close(fig)


def pick_approaches(fs: FrameSet, results: list[FrameResult]) -> tuple[tuple[int, int],
                                                                        tuple[int, int] | None]:
    """(start, goal) frames of the solved and the failed approach panels.

    Solved: path outside the buffer, length in :data:`APPROACH_LENGTH_M`; failed: any
    failure. In both, the goal frame's costmap with the most known cells wins (clearest
    picture). ``None`` for the failure if every problem was solved.
    """
    def known(r: FrameResult) -> int:
        return int((fs.occupancy[r.index] != -1).sum())

    lo, hi = APPROACH_LENGTH_M
    ok = [r for r in results if r.success and r.min_h >= 0 and lo <= r.length_m <= hi]
    ok = ok or [r for r in results if r.success] or results
    fail = [r for r in results if not r.success]
    a = max(ok, key=known)
    b = max(fail, key=known) if fail else None
    return (a.start, a.index), ((b.start, b.index) if b else None)


def _approach(fs: FrameSet, start: int, goal: int) -> Approach:
    for a in approach_problems(fs):
        if (a.start, a.goal) == (start, goal):
            return a
    raise SystemExit(f"({start}, {goal}) is not an approach problem of {fs.name}; "
                     "unpin APPROACH_OK/APPROACH_FAIL")


def fig_approach(fs: FrameSet, pair: tuple[int, int], stem: str, out: Path,
                 safety_name: str) -> dict[str, object]:
    """One approach problem: the whole costmap, the plan, and the person's walk."""
    a = _approach(fs, *pair)
    p = plan_approach(fs, a, make_filter(safety_name))
    fig, ax = plt.subplots(figsize=(2.3, 2.3))
    draw_plan(ax, p, title="", lw=paper_style.LW, labels=False)
    draw_walked(ax, a.walked, lw=2 * paper_style.LW)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    paper_style.save(fig, out / stem)
    plt.close(fig)
    return {"bag": fs.name, "start_frame": a.start, "goal_frame": a.goal,
            "lead_s": round(a.lead_s, 2), "walked_m": round(a.walked_m, 2),
            "success": p.rrt.success, "nodes": len(p.rrt.tree.states),
            "iterations": p.rrt.iterations, "path_m": round(p.path_length, 2),
            "min_h_m": round(p.path_min_h, 3), "rrt_ms": round(p.ms["rrt"], 1)}


def fig_approach_lead(sweep: dict[str, dict[float, dict[str, float]]], out: Path) -> None:
    """Success rate and median path length vs lead time, one line per scene (column)."""
    fig, (ax_s, ax_l) = plt.subplots(2, 1, figsize=(paper_style.COLUMN_IN, 2.4), sharex=True)
    for (b, by_lead), c in zip(sweep.items(), SCENE_COLORS):
        x = list(by_lead)
        kw = dict(color=c, lw=2 * paper_style.LW, marker="o", ms=3, label=SCENES.get(b, b))
        ax_s.plot(x, [100 * by_lead[ld]["success_rate"] for ld in x], **kw)
        ax_l.plot(x, [by_lead[ld]["length_m_median"] for ld in x], **kw)
    ax_s.set_ylabel("success (%)")
    ax_l.set_ylabel("median path (m)")
    ax_l.set_xlabel("lead time (s)")
    ax_l.set_xticks(list(LEADS_S))
    for a in (ax_s, ax_l):
        a.grid(True, lw=0.3, color="0.85")
    ax_s.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
                borderaxespad=0.1, handlelength=1.8)
    fig.align_ylabels([ax_s, ax_l])
    fig.tight_layout(h_pad=0.4)
    paper_style.save(fig, out / "fig_approach_lead")
    plt.close(fig)


def table_filters(rows: dict[tuple[str, str], list[FrameResult]], out: Path
                  ) -> dict[str, dict[str, float]]:
    """``table_filters.tex`` and ``filters.csv``: filters x problem kinds, scenes pooled.

    ``rows`` maps (problem kind label, filter name) to the pooled results.
    """
    sums = {f"{k} / {f}": summarize(r) for (k, f), r in rows.items()}
    with open(out / "filters.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        keys = list(next(iter(sums.values())))
        wr.writerow(["problems / filter", *keys])
        for name, sm in sums.items():
            wr.writerow([name, *[sm[k] for k in keys]])
    label = {"noop": "No-Op", "cbf": "CBF"}
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Problems & Filter & Success & RRT (ms) & Length (m) & min $h$ (m) & Cut "
             r"& Braked \\", r"\midrule"]
    prev = None
    for (k, f), r in rows.items():
        sm = summarize(r)
        if prev is not None and k != prev:
            lines.append(r"\midrule")
        lines.append(f"{k if k != prev else ''} & {label.get(f, f)} & "
                     f"{_fmt(100 * sm['success_rate'], 0)}\\% & {_fmt(sm['rrt_ms_median'], 1)} & "
                     f"{_fmt(sm['length_m_median'], 2)} & {_fmt(sm['min_h_median'], 2)} & "
                     f"{_fmt(100 * sm['clearance_stop_rate'], 1)}\\% & "
                     f"{_fmt(100 * sm['braked_rate'], 0)}\\% \\\\")
        prev = k
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_filters.tex").write_text("\n".join(lines) + "\n")
    return sums


def fig_cbf_sweep(sweep: dict[tuple[float, float], dict[str, float]],
                  base: dict[str, float], out: Path) -> None:
    """Approach success, clearance stops and braking vs ``l``, one line per ``alpha``."""
    fig, axs = plt.subplots(3, 1, figsize=(paper_style.COLUMN_IN, 3.2), sharex=True)
    panels = (("success_rate", 100.0, "success (%)"),
              ("clearance_stop_rate", 100.0, "cut (%)"),
              ("braked_rate", 100.0, "braked (%)"))
    for ax, (key, scale, ylabel) in zip(axs, panels):
        for al, c in zip(SWEEP_ALPHA, ALPHA_COLORS):
            ax.plot(SWEEP_L_M, [scale * sweep[(l_m, al)][key] for l_m in SWEEP_L_M],
                    color=c, lw=2 * paper_style.LW, marker="o", ms=3,
                    label=f"CBF, $\\alpha$ = {al:g} s$^{{-1}}$")
        ax.axhline(scale * base[key], color="0.5", lw=2 * paper_style.LW, ls="--",
                   label="No-Op")
        ax.set_ylabel(ylabel)
        ax.grid(True, lw=0.3, color="0.85")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1].set_xlabel("look-ahead $l$ (m)")
    axs[-1].set_xticks(list(SWEEP_L_M))
    axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False,
                  borderaxespad=0.1, handlelength=1.8)
    fig.align_ylabels(list(axs))
    fig.tight_layout(h_pad=0.4)
    paper_style.save(fig, out / "fig_cbf_sweep")
    plt.close(fig)


def _fmt(v: float, nd: int) -> str:
    return "--" if not math.isfinite(v) else f"{v:.{nd}f}"


def table_metrics(per_bag: dict[str, list[FrameResult]], out: Path,
                  csv_name: str = "metrics") -> dict[str, dict[str, float]]:
    """Per-scene summaries (plus ``"all"``), written to ``<csv_name>.csv``.

    The LaTeX table is :func:`table_scenes`, which stacks two of these.
    """
    sums = {b: summarize(r) for b, r in per_bag.items()}
    allr = [x for r in per_bag.values() for x in r]
    sums["all"] = summarize(allr)
    with open(out / f"{csv_name}.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        keys = list(sums["all"])
        wr.writerow(["scene", *keys])
        for b, s in sums.items():
            wr.writerow([SCENES.get(b, b), *[s[k] for k in keys]])
    return sums


def table_scenes(blocks: dict[str, dict[str, dict[str, float]]], out: Path) -> None:
    """``table_scenes.tex`` (booktabs): one block of per-scene rows per kind of problem.

    Parameters
    ----------
    blocks : dict
        Block label (e.g. ``"Current pose"``) -> :func:`table_metrics` summaries.
    out : Path
        Output folder.

    Notes
    -----
    Columns: problems with a goal region (``with_goal``: frames from the current pose,
    approach problems otherwise), success rate, median RRT time, median path length,
    median lowest clearance on the path, and the share of tree rollouts the ``h`` check
    cut short (``clearance_stop_rate``).
    """
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Problems & Scene & Count & Success & RRT (ms) & Length (m) & min $h$ (m) & Cut \\"]
    for label, sums in blocks.items():
        lines.append(r"\midrule")
        for k, (b, s) in enumerate(sums.items()):
            if b == "all":
                lines.append(r"\cmidrule(l){2-8}")
            lines.append(f"{label if k == 0 else ''} & {SCENES.get(b, 'All')} & "
                         f"{s['with_goal']} & {_fmt(100 * s['success_rate'], 0)}\\% & "
                         f"{_fmt(s['rrt_ms_median'], 1)} & {_fmt(s['length_m_median'], 2)} & "
                         f"{_fmt(s['min_h_median'], 2)} & "
                         f"{_fmt(100 * s['clearance_stop_rate'], 1)}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_scenes.tex").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Make all figures and tables (see the module docstring)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    p.add_argument("--frames", type=Path, default=FRAMES_DIR)
    p.add_argument("--filter", default="cbf", choices=sorted(FILTERS),
                   help="filter of the figures and per-scene tables (default cbf)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="plan at most this many frames per bag (quick check)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                   help="planning processes (1: serial, clean timings)")
    args = p.parse_args(argv)
    t0 = time.perf_counter()
    paper_style.apply()
    args.out.mkdir(parents=True, exist_ok=True)

    bags = [b for b in SCENES if (args.frames / b / "frames.npz").exists()]
    for b in SCENES:
        if b not in bags:
            print(f"warning: no frames for {b} in {args.frames}", file=sys.stderr)
    if EXAMPLE_BAG not in bags:
        print(f"error: {args.frames / EXAMPLE_BAG} is needed", file=sys.stderr)
        return 1
    mf = args.max_frames
    sets = {b: _frames(str(args.frames / b), mf) for b in bags}

    # Every planning run, in parallel: (key, job).
    cbf_default = make_filter("cbf")
    keyed: list[tuple[tuple[object, ...], Job]] = []
    for b in bags:
        fd = str(args.frames / b)
        for name in dict.fromkeys((args.filter, BASELINE)):
            keyed.append((("current", name, b), (fd, mf, "current", 0.0, name, ())))
            keyed.append((("approach", name, b, APPROACH_LEAD_S),
                          (fd, mf, "approach", APPROACH_LEAD_S, name, ())))
        for ld in LEADS_S:
            if ld != APPROACH_LEAD_S:
                keyed.append((("approach", args.filter, b, ld),
                              (fd, mf, "approach", ld, args.filter, ())))
        for l_m in SWEEP_L_M:
            for al in SWEEP_ALPHA:
                keyed.append((("sweep", l_m, al, b),
                              (fd, mf, "approach", APPROACH_LEAD_S, "cbf",
                               (("lookahead_m", l_m), ("alpha", al)))))
    print(f"planning {len(keyed)} runs in {args.jobs} processes ...", flush=True)
    res = dict(zip([k for k, _ in keyed], run_jobs([j for _, j in keyed], args.jobs)))
    print(f"planned in {time.perf_counter() - t0:.0f} s", flush=True)

    safety = make_filter(args.filter)
    per_bag = {b: res[("current", args.filter, b)] for b in bags}
    pinned = mf is None                       # a quick check has too few frames for the pins
    i = EXAMPLE_FRAME if EXAMPLE_FRAME is not None and pinned else pick_example(
        sets[EXAMPLE_BAG], per_bag[EXAMPLE_BAG])
    results: dict[str, object] = {
        "filter": safety.name, "filter_params": asdict(safety) if args.filter == "cbf" else {},
        "limits": asdict(GlideLimits()), "rrt": asdict(RRTParams())}
    if isinstance(results["filter_params"], dict):
        results["filter_params"].pop("last", None)
    results["example"] = fig_pipeline(sets[EXAMPLE_BAG], i, args.out, args.filter)
    fig_legend(args.out)
    results["seeds"] = fig_seeds(sets[EXAMPLE_BAG], i, args.out, args.filter)
    fig_sequence(per_bag[SEQUENCE_BAG], args.out)
    sums = table_metrics(per_bag, args.out)
    results["metrics"] = {SCENES.get(b, b): s for b, s in sums.items()}

    # Approach problems: plan from the pose APPROACH_LEAD_S before each seat frame.
    appr = {b: res[("approach", args.filter, b, APPROACH_LEAD_S)] for b in bags}
    asums = table_metrics(appr, args.out, "approach")
    table_scenes({"Current pose": sums, f"Approach ({APPROACH_LEAD_S:g} s)": asums}, args.out)
    walked = [float(np.linalg.norm(fs.pose[r.index, :2] - fs.pose[r.start, :2]))
              for b, fs in sets.items() for r in appr[b]]
    results["approach"] = {"lead_s": APPROACH_LEAD_S,
                           "metrics": {SCENES.get(b, b): s for b, s in asums.items()},
                           "start_to_goal_frame_m_median": float(np.median(walked))}
    ok, fail = pick_approaches(sets[APPROACH_BAG], appr[APPROACH_BAG])
    if pinned:
        ok, fail = APPROACH_OK or ok, APPROACH_FAIL or fail
    results["approach"]["ok"] = fig_approach(sets[APPROACH_BAG], ok, "fig_approach_ok",
                                             args.out, args.filter)
    results["approach"]["fail"] = fig_approach(sets[APPROACH_BAG], fail or ok,
                                               "fig_approach_fail", args.out, args.filter)
    lead_sums = {b: {ld: summarize(res[("approach", args.filter, b, ld)]) for ld in LEADS_S}
                 for b in bags}
    fig_approach_lead(lead_sums, args.out)
    results["approach"]["lead_sweep"] = {SCENES.get(b, b): {str(k): v for k, v in d.items()}
                                         for b, d in lead_sums.items()}

    # No-Op vs CBF, and the CBF parameter sweep.
    def pooled(*key: object) -> list[FrameResult]:
        return [r for b in bags for r in res[(key[0], key[1], b, *key[2:])]]

    rows = {(kind, name): pooled(kind, name, *extra)
            for kind, extra in (("current", ()), ("approach", (APPROACH_LEAD_S,)))
            for name in dict.fromkeys((BASELINE, args.filter))}
    rows = {(("Current pose" if k == "current" else f"Approach ({APPROACH_LEAD_S:g} s)"), f): r
            for (k, f), r in rows.items()}
    results["filters"] = table_filters(rows, args.out)
    sweep = {(l_m, al): summarize([r for b in bags for r in res[("sweep", l_m, al, b)]])
             for l_m in SWEEP_L_M for al in SWEEP_ALPHA}
    base = summarize(pooled("approach", BASELINE, APPROACH_LEAD_S))
    fig_cbf_sweep(sweep, base, args.out)
    results["cbf_sweep"] = {"kappa": cbf_default.kappa,  # type: ignore[attr-defined]
                            "runs": [{"lookahead_m": l_m, "alpha": al, **sm}
                                     for (l_m, al), sm in sweep.items()]}

    results["frames_meta"] = {SCENES[b]: fs.meta for b, fs in sets.items()}
    (args.out / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    a = sums["all"]
    print(f"[{safety.name}] all scenes: {a['with_goal']}/{a['frames']} frames with a goal, "
          f"success {100 * a['success_rate']:.0f}%, "
          f"{100 * a['clearance_stop_rate']:.1f}% of rollouts cut by the h check; "
          f"example frame {i}")
    a = asums["all"]
    print(f"[{safety.name}] approach ({APPROACH_LEAD_S:g} s lead): {a['with_goal']} problems, "
          f"success {100 * a['success_rate']:.0f}%, median path {a['length_m_median']:.2f} m, "
          f"{100 * a['clearance_stop_rate']:.1f}% of rollouts cut by the h check")
    print(f"wrote {len(list(args.out.glob('*.pdf')))} PDFs, "
          f"{len(list(args.out.glob('table_*.tex')))} tables, "
          f"{len(list(args.out.glob('*.csv')))} CSVs, "
          f"results.json to {args.out} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
