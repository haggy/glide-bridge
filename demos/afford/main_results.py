#!/usr/bin/env python3
"""Every figure and table of the EC 518 report (``paper_afford/``), from the saved data.

The report's LaTeX reads what this writes to ``figures_afford/`` (``\\gen`` in
``paper_afford/main.tex``). Figures are made at their final size with
:mod:`src.planner_cbf.paper_style` (3.5 in column / 7.16 in text, 8 pt serif, vector
PDF), one PDF per ``\\subfloat`` panel.

Run (uv env with the ``model`` group, from the repo root)::

    uv run python demos/afford/main_results.py                 # all figures
    uv run python demos/afford/main_results.py --list-teaser   # candidate teaser frames

Outputs in ``--out`` (default ``figures_afford/``):

- ``fig_teaser_camera.pdf``, ``fig_teaser_bev.pdf``, ``fig_teaser_goal.pdf``: Fig. 2, one
  held-out frame through the pipeline (camera + heatmap, bird's-eye view of the heat,
  costmap with seat cells, goal region and the navigation-function path).
- ``results.json``: the numbers the captions quote, by figure.

Inputs:

- the bag of :data:`TEASER_BAG` (``data/bags/``) for the full-resolution color and depth;
- the affordance checkpoint :data:`CKPT` (the best model in ``demos/README.md``);
- ``data/cbf_frames/<bag>/frames.npz`` from ``demos/cbf/export_frames.py``: the costmap
  with the seat cells already projected (same checkpoint, recorded in its
  ``meta.json``), the odom pose and the costmap origin per frame.

Notes
-----
Deterministic: the model runs in eval mode, the floor RANSAC is seeded, and the
navigation function has no randomness. The teaser frame is pinned in
:data:`TEASER_FRAME` because the caption refers to it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import numpy.typing as npt

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.model.bev import CAM_IN_BASE, CELL, HEAT_PLACEHOLDER_VAL, XLIM, YLIM  # noqa: E402
from src.nav.navfn import cost_to_goal, gradient, seat_goals, steer, step_costs, trace  # noqa: E402
from src.planner_cbf import paper_style  # noqa: E402
from src.planner_cbf.plot import GOAL_RGB, ROBOT_COLOR, SEAT_RGB, costmap_rgb  # noqa: E402

FRAMES_DIR: Path = ROOT / "data" / "cbf_frames"
BAGS_DIR: Path = ROOT / "data" / "bags"
CKPT: Path = ROOT / "data" / "runs" / "2026-12-04_with_ade_heatmap" / "best.pt"
# Held out from training (src.model.dataset.VAL_RECORDINGS), so the teaser shows the
# model on a building it never saw.
TEASER_BAG: str = "rosbag2_alpha_033_2026-11-22_04-59-27"   # atrium lounge (night)
# Index into frames.npz of TEASER_BAG; None picks one (pick_teaser). Pin once cited.
# 35 = armchairs around the atrium; 242 also lights up the staircase (a known false
# positive), so it isn't used.
TEASER_FRAME: int | None = 35
REACH_M: float = 1.0                 # goal = free cells within this path distance of a seat
VIEW_X_M: tuple[float, float] = (-3.0, 3.0)    # robot frame, m, + = right
VIEW_Y_M: tuple[float, float] = (-1.0, 6.0)    # robot frame, m, + = forward
HEAT_FLOOR: float = 0.05             # heat below this isn't drawn
PATH_COLOR: str = "#2f6fd6"
INFERNO = matplotlib.colormaps["inferno"]


@dataclass
class GoalPlan:
    """Navigation-function plan on one exported frame (odom frame unless noted)."""

    occupancy: npt.NDArray[np.int8]      # (H, W) costmap with seat cells = HEAT_PLACEHOLDER_VAL
    origin: npt.NDArray[np.float64]      # (2,) m, corner of cell [0, 0]
    resolution: float                    # m
    pose: npt.NDArray[np.float64]        # (3,) x, y (m), yaw (rad)
    seats: npt.NDArray[np.bool_]         # (H, W)
    goals: npt.NDArray[np.bool_]         # (H, W)
    path_xy: npt.NDArray[np.float64]     # (K, 2) m, robot -> goal region down -grad D
    cost_here: float                     # D at the robot, cost-weighted m (inf: unreachable)
    angular_z: float                     # rad/s, + = left
    reached: bool                        # path ends in the goal region


def load_frames(bag: str) -> dict[str, npt.NDArray]:
    """``frames.npz`` of one bag as a dict of arrays (see ``demos/cbf/export_frames.py``)."""
    with np.load(FRAMES_DIR / bag / "frames.npz") as z:
        return {k: z[k] for k in z.files}


def plan_goal(fr: dict[str, npt.NDArray], i: int) -> GoalPlan:
    """Seat cells -> goal region -> cost-to-goal field -> path and steering command.

    Parameters
    ----------
    fr : dict
        :func:`load_frames` output.
    i : int
        Frame index.

    Returns
    -------
    GoalPlan

    Notes
    -----
    Same calls as the live viewer (``src.nav.navfn``): ``step_costs`` (unknown = free),
    ``seat_goals`` within :data:`REACH_M`, multi-source Dijkstra ``cost_to_goal``, then
    the path is traced down ``-grad D`` from the robot for up to 12 m, and ``steer``
    gives the yaw-rate command (look-ahead 0.8 m, +-0.6 rad/s).
    """
    occ: npt.NDArray[np.int8] = fr["occupancy"][i]
    res = float(fr["resolution"])
    origin: npt.NDArray[np.float64] = fr["origin"][i].astype(float)
    pose: npt.NDArray[np.float64] = fr["pose"][i].astype(float)
    seats: npt.NDArray[np.bool_] = occ == HEAT_PLACEHOLDER_VAL
    cost = step_costs(occ)
    goals = seat_goals(seats, cost, res, reach_m=REACH_M)
    D = cost_to_goal(cost, goals, res)
    grad = gradient(D)
    start_uv = ((pose[0] - origin[0]) / res - 0.5, (pose[1] - origin[1]) / res - 0.5)
    uv = trace(D, start_uv, length_cells=12.0 / res, grad=grad)
    path_xy = origin + (uv + 0.5) * res
    cmd = steer(D, origin, res, pose, grad=grad)
    r, c = int(round(uv[-1, 1])), int(round(uv[-1, 0]))
    reached = bool(0 <= r < goals.shape[0] and 0 <= c < goals.shape[1] and goals[r, c])
    return GoalPlan(occ, origin, res, pose, seats, goals, path_xy, float(cmd.cost_here),
                    float(cmd.angular_z), reached)


def path_length(xy: npt.NDArray[np.float64]) -> float:
    """Polyline length, m."""
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


def to_robot(xy: npt.NDArray[np.float64], pose: npt.NDArray[np.float64]
             ) -> npt.NDArray[np.float64]:
    """Odom points -> robot frame (x = right, y = forward), m.

    Notes
    -----
    ``d = xy - p``; ``forward = d . (cos yaw, sin yaw)``, ``left = d . (-sin yaw, cos yaw)``,
    ``right = -left``.
    """
    d = xy - pose[:2]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([-(-s * d[:, 0] + c * d[:, 1]), c * d[:, 0] + s * d[:, 1]], axis=1)


def robot_view(img: npt.NDArray[np.float64], p: GoalPlan) -> npt.NDArray[np.float32]:
    """Resample an odom-frame costmap image into the robot frame, forward up.

    Parameters
    ----------
    img : np.ndarray
        (H, W, 3) float, row = odom y, col = odom x (as the costmap).
    p : GoalPlan

    Returns
    -------
    np.ndarray
        (ny, nx, 4) float32 RGBA over :data:`VIEW_X_M` x :data:`VIEW_Y_M`, row 0 =
        farthest forward (for ``imshow`` with the default origin). Outside the costmap
        window alpha is 0, so the axes background shows.
    """
    xs = np.arange(VIEW_X_M[0] + p.resolution / 2, VIEW_X_M[1], p.resolution)
    ys = np.arange(VIEW_Y_M[1] - p.resolution / 2, VIEW_Y_M[0], -p.resolution)
    right, fwd = np.meshgrid(xs, ys)
    c, s = math.cos(p.pose[2]), math.sin(p.pose[2])
    ox = p.pose[0] + fwd * c + right * s           # left = -right; odom = p + f*u + l*n
    oy = p.pose[1] + fwd * s - right * c
    map_x = ((ox - p.origin[0]) / p.resolution - 0.5).astype(np.float32)
    map_y = ((oy - p.origin[1]) / p.resolution - 0.5).astype(np.float32)
    rgba: npt.NDArray[np.float32] = np.dstack([img, np.ones(img.shape[:2])]).astype(np.float32)
    return cv2.remap(rgba, map_x, map_y, cv2.INTER_NEAREST,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0.0, 0.0, 0.0, 0.0))


def pick_teaser(fr: dict[str, npt.NDArray]) -> list[tuple[int, float, int]]:
    """Candidate teaser frames: (index, path length m, seat cells), best first.

    A candidate's path reaches the goal region and is 1.5-4 m long (the robot is not
    already there), and it has at least 40 seat cells (a clear seat). Ranked by seat
    cells, so the seat is large in the view.
    """
    out: list[tuple[int, float, int]] = []
    for i in range(len(fr["t"])):
        if (fr["occupancy"][i] == HEAT_PLACEHOLDER_VAL).sum() < 40:
            continue
        p = plan_goal(fr, i)
        L = path_length(p.path_xy)
        if p.reached and 1.5 <= L <= 4.0:
            out.append((i, L, int(p.seats.sum())))
    return sorted(out, key=lambda r: -r[2])


def fig_teaser(out: Path, i: int) -> dict[str, object]:
    """Fig. 2: camera + heatmap, BEV heat, goal region and path (three PDFs).

    Parameters
    ----------
    out : Path
        Output folder.
    i : int
        Frame index into ``frames.npz`` of :data:`TEASER_BAG`.

    Returns
    -------
    dict
        Numbers for the caption (frame time, heat peak, path length, command).
    """
    from src.model.bev import bev, load_up_frames     # mcap; only needed here
    from src.model.infer import HeatmapPredictor, overlay   # torch; only needed here

    fr = load_frames(TEASER_BAG)
    t = float(fr["t"][i])
    frame = load_up_frames(BAGS_DIR / TEASER_BAG, [t])[t]
    heat: npt.NDArray[np.float32] = HeatmapPredictor(CKPT)(frame.rgb)     # (H, W) in [0, 1]
    p = plan_goal(fr, i)

    # (a) camera + heatmap
    rgb = overlay(frame.rgb, heat, alpha=0.6, floor=HEAT_FLOOR)
    w = paper_style.COLUMN_IN - 0.15     # in; leaves room for the subfloat
    fig, ax = plt.subplots(figsize=(w, w * rgb.shape[0] / rgb.shape[1]))
    ax.imshow(rgb, interpolation="bilinear")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    paper_style.save(fig, out / "fig_teaser_camera")
    plt.close(fig)

    # (b) BEV of the heat, robot frame (camera CAM_IN_BASE[0] m behind the base)
    bev_rgb, (bev_h,), floor_how = bev(frame, [heat])
    seen = ~np.isnan(bev_rgb).any(-1)
    gray = np.where(seen, 0.55 + 0.35 * np.nan_to_num(bev_rgb.mean(-1)), 1.0)
    img = np.repeat(gray[..., None], 3, -1)
    h = np.nan_to_num(bev_h)
    hot = h >= HEAT_FLOOR
    img[hot] = INFERNO(h[hot])[:, :3]
    cam_y = CAM_IN_BASE[0]
    side = 1.6
    fig, ax = plt.subplots(figsize=(side, side * (VIEW_Y_M[1] - VIEW_Y_M[0])
                                    / (VIEW_X_M[1] - VIEW_X_M[0])))
    ax.imshow(img, origin="lower", interpolation="nearest",
              extent=(XLIM[0], XLIM[1], YLIM[0] + cam_y, YLIM[1] + cam_y))
    _robot_marker(ax)
    _view_axes(ax)
    paper_style.save(fig, out / "fig_teaser_bev")
    plt.close(fig)

    # (c) costmap in the robot frame: seat cells, goal region, path
    view = robot_view(costmap_rgb(p.occupancy, p.seats, p.goals), p)
    path_r = to_robot(p.path_xy, p.pose)
    fig, ax = plt.subplots(figsize=(side, side * (VIEW_Y_M[1] - VIEW_Y_M[0])
                                    / (VIEW_X_M[1] - VIEW_X_M[0])))
    ax.add_patch(Rectangle((VIEW_X_M[0], VIEW_Y_M[0]), VIEW_X_M[1] - VIEW_X_M[0],
                           VIEW_Y_M[1] - VIEW_Y_M[0], facecolor="white", edgecolor="0.75",
                           hatch="////", lw=0, zorder=0))   # outside the costmap window
    ax.imshow(view, interpolation="nearest", extent=(*VIEW_X_M, *VIEW_Y_M), zorder=1)
    ax.plot(path_r[:, 0], path_r[:, 1], color=PATH_COLOR, lw=1.0, zorder=3)
    ax.plot(path_r[-1, 0], path_r[-1, 1], marker="o", color=PATH_COLOR, ms=3, ls="", zorder=3)
    _robot_marker(ax)
    _view_axes(ax, ylabel=False)
    paper_style.save(fig, out / "fig_teaser_goal")
    plt.close(fig)

    fig_teaser_legend(out)
    py, px = np.unravel_index(int(np.argmax(heat)), heat.shape)
    return {"bag": TEASER_BAG, "frame": i, "t_s": round(t, 2),
            "heat_peak": round(float(heat.max()), 2), "peak_px": [int(px), int(py)],
            "bev_floor": floor_how, "seat_cells": int(p.seats.sum()),
            "goal_cells": int(p.goals.sum()), "path_m": round(path_length(p.path_xy), 2),
            "cost_to_goal_m": round(p.cost_here, 2),
            "angular_z_rps": round(p.angular_z, 2), "reached": p.reached}


def fig_teaser_legend(out: Path) -> None:
    """Legend strip under the teaser's two map panels (column width)."""
    handles = [
        Patch(facecolor=INFERNO(0.75)[:3], label="sittability"),
        Patch(color=SEAT_RGB, label="seat cells"),
        Patch(color=0.55 * np.ones(3) + 0.45 * np.array(GOAL_RGB), label="goal region"),
        Patch(color=(0.12, 0.12, 0.12), label="obstacle"),
        Line2D([], [], color=PATH_COLOR, lw=1.0, marker="o", ms=3, markevery=[1],
               label="path"),
        Patch(facecolor="white", edgecolor="0.75", hatch="////", lw=0,
              label="outside costmap"),
    ]
    fig = plt.figure(figsize=(paper_style.COLUMN_IN, 0.42))
    fig.legend(handles=handles, loc="center", ncol=3, frameon=False, handlelength=1.4,
               columnspacing=0.8, labelspacing=0.3)
    paper_style.save(fig, out / "fig_teaser_legend")
    plt.close(fig)


def _robot_marker(ax: plt.Axes) -> None:
    """The Glide at the origin of the robot frame, heading up."""
    ax.plot(0, 0, marker="^", color=ROBOT_COLOR, ms=5, ls="", zorder=4)


def _view_axes(ax: plt.Axes, ylabel: bool = True) -> None:
    """Common limits, 1 m ticks and labels of the two map panels."""
    ax.set_xlim(*VIEW_X_M)
    ax.set_ylim(*VIEW_Y_M)
    ax.set_xticks(np.arange(VIEW_X_M[0], VIEW_X_M[1] + 0.1, 1.0))
    ax.set_yticks(np.arange(VIEW_Y_M[0] + 1, VIEW_Y_M[1] + 0.1, 1.0))
    ax.set_xlabel("right (m)")
    if ylabel:
        ax.set_ylabel("forward (m)")
    else:
        ax.set_yticklabels([])
    ax.set_aspect("equal")
    ax.tick_params(length=2, pad=1)
    ax.figure.subplots_adjust(left=0.2 if ylabel else 0.06, right=0.98, bottom=0.14, top=0.99)


def main(argv: list[str] | None = None) -> int:
    """Make all figures (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "figures_afford")
    ap.add_argument("--list-teaser", action="store_true",
                    help="print candidate teaser frames of TEASER_BAG and exit")
    args = ap.parse_args(argv)

    fr = load_frames(TEASER_BAG)
    if args.list_teaser:
        for i, L, n in pick_teaser(fr)[:15]:
            print(f"frame {i:4d}  t {fr['t'][i]:6.1f} s  path {L:.2f} m  seat cells {n}")
        return 0

    paper_style.apply()
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {}
    i = TEASER_FRAME if TEASER_FRAME is not None else pick_teaser(fr)[0][0]
    results["teaser"] = fig_teaser(args.out, i)
    print("teaser:", results["teaser"])
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
