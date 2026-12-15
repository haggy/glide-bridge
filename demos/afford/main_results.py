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
- ``fig_pipeline.pdf``: Fig. 3, the offline half (one training frame, :data:`LABEL_EXAMPLE`,
  through gate, grounding, SAM, cross-check, target, training) and the online half (the
  teaser frame through the model, BEV, goal region and path, command).
- ``fig_arch.pdf``: Fig. 4, AffordGlide (frozen YOLO26n, trained head, parameter count
  read from :data:`CKPT`).
- ``table_data.tex``, ``table_main.tex``, ``table_ablation.tex``, ``table_bench.tex``:
  the Results tables (tabular only; captions are in ``main.tex``), from the scores of
  ``demos/afford/evaluate.py`` (cached in ``data/afford_eval/scores.json``; ``--rescore``).
- ``fig_qual.pdf``: example frames (:data:`QUAL_FRAMES`) through target, ours, OOAL, YOLO.
- ``fig_live.pdf``: stills of the Dec 3 live run (:data:`LIVE_CLIP`, from the Drive
  folder "Planner Previews", in ``data/videos/live_1203/``).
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
from src.model.bev import (CAM_IN_BASE, CELL, HEAT_PLACEHOLDER_VAL, XLIM, YLIM,  # noqa: E402
                           UpFrame)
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
# BEV raster extent in the robot frame (right, forward), m: the camera sits
# CAM_IN_BASE[0] m behind the base.
BEV_EXTENT: tuple[float, float, float, float] = (
    XLIM[0], XLIM[1], YLIM[0] + CAM_IN_BASE[0], YLIM[1] + CAM_IN_BASE[0])
# Training frame shown going through the labeling steps in Fig. 3 (label source run
# folder, frame PNG): lab, a folding chair and an office chair, no box left out.
LABEL_EXAMPLE: tuple[str, str] = ("bag_1126_up",
                                  "rosbag2_alpha_033_2026-11-26_03-56-45_up_t2.0.png")
MASK_COLORS: tuple[str, ...] = ("#2f6fd6", "#e8871e", "#8e44ad", "#30a14e")
TRAINED_FC: str = "#dce8f8"          # diagram fill: trained part
FROZEN_FC: str = "0.88"              # diagram fill: frozen / fixed part
STEP_FC: str = "white"               # diagram fill: other steps
# This report's page (ieeeconf + \overrideIEEEmargins): \columnwidth = 245.72 pt and
# \textwidth = 505.89 pt (TeX points, 72.27 per in), a little narrower than
# paper_style's 3.5 / 7.16 in.
PAGE_COLUMN_IN: float = 245.71811 / 72.27
PAGE_TEXT_IN: float = 505.89 / 72.27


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


def online_frame(i: int) -> tuple[float, UpFrame, npt.NDArray[np.float32], GoalPlan]:
    """One frame of :data:`TEASER_BAG` through the online half of the pipeline.

    Parameters
    ----------
    i : int
        Frame index into ``frames.npz`` of :data:`TEASER_BAG`.

    Returns
    -------
    t : float
        Frame time, s since the bag's first up-camera frame.
    frame : UpFrame
        Full-resolution color, depth and intrinsics from the bag.
    heat : np.ndarray
        (H, W) float32 heatmap in [0, 1] from :data:`CKPT`.
    plan : GoalPlan
        Goal region, path and command on the exported costmap.
    """
    from src.model.bev import load_up_frames     # mcap; only needed here
    from src.model.infer import HeatmapPredictor   # torch; only needed here

    fr = load_frames(TEASER_BAG)
    t = float(fr["t"][i])
    frame = load_up_frames(BAGS_DIR / TEASER_BAG, [t])[t]
    heat: npt.NDArray[np.float32] = HeatmapPredictor(CKPT)(frame.rgb)
    return t, frame, heat, plan_goal(fr, i)


def bev_heat_rgb(frame: UpFrame, heat: npt.NDArray[np.float32]
                 ) -> tuple[npt.NDArray[np.float64], str]:
    """Bird's-eye view of the heat over the floor's gray level, robot frame.

    Returns
    -------
    img : np.ndarray
        (ny, nx, 3) float RGB, row 0 = nearest (``imshow(origin="lower")`` with
        :data:`BEV_EXTENT`). Unseen cells white, seen cells gray (brightness of the
        camera image), cells with heat >= :data:`HEAT_FLOOR` in inferno.
    floor_how : str
        How the floor plane was found (RANSAC fit or the nominal height).
    """
    from src.model.bev import bev     # mcap; only needed here

    bev_rgb, (bev_h,), floor_how = bev(frame, [heat])
    seen = ~np.isnan(bev_rgb).any(-1)
    gray = np.where(seen, 0.55 + 0.35 * np.nan_to_num(bev_rgb.mean(-1)), 1.0)
    img: npt.NDArray[np.float64] = np.repeat(gray[..., None], 3, -1)
    h = np.nan_to_num(bev_h)
    hot = h >= HEAT_FLOOR
    img[hot] = INFERNO(h[hot])[:, :3]
    return img, floor_how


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
    from src.model.infer import overlay   # torch; only needed here

    t, frame, heat, p = online_frame(i)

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
    img, floor_how = bev_heat_rgb(frame, heat)
    side = 1.6
    fig, ax = plt.subplots(figsize=(side, side * (VIEW_Y_M[1] - VIEW_Y_M[0])
                                    / (VIEW_X_M[1] - VIEW_X_M[0])))
    ax.imshow(img, origin="lower", interpolation="nearest", extent=BEV_EXTENT)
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


class Canvas:
    """A figure whose single axes is measured in inches, for block diagrams.

    Parameters
    ----------
    w, h : float
        Figure size, in. Data coordinates run from (0, 0) at the lower left to
        (w, h), so positions and sizes below are inches on the page.
    """

    def __init__(self, w: float, h: float) -> None:
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes((0.0, 0.0, 1.0, 1.0))
        self.w, self.h = w, h

    def finish(self) -> None:
        """Fix the limits (``imshow`` moves them) and hide the axes."""
        self.ax.set_xlim(0, self.w)
        self.ax.set_ylim(0, self.h)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    def image(self, img: npt.NDArray, x: float, y: float, w: float, h: float,
              label: str | None = None, interpolation: str = "bilinear",
              origin: str = "upper") -> None:
        """Image filling the box with lower-left corner (x, y), size w x h in, framed."""
        self.ax.imshow(img, extent=(x, x + w, y, y + h), interpolation=interpolation,
                       origin=origin, zorder=1)
        self.ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=0.4, ec="0.3", zorder=3))
        if label is not None:
            self.ax.text(x + w / 2, y - 0.04, label, ha="center", va="top",
                         fontsize=paper_style.FONT_PT - 1)

    def box(self, x: float, y: float, w: float, h: float, text: str,
            fc: str = STEP_FC, hatch: str | None = None, fontsize: float | None = None,
            ls: str = "-") -> None:
        """Rounded box with centred text."""
        from matplotlib.patches import FancyBboxPatch
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                         fc=fc, ec="0.25", lw=0.5, hatch=hatch, ls=ls,
                                         zorder=2))
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", zorder=4,
                     fontsize=fontsize or paper_style.FONT_PT - 1, linespacing=1.15)

    def arrow(self, xy0: tuple[float, float], xy1: tuple[float, float],
              text: str | None = None, path: list[tuple[float, float]] | None = None) -> None:
        """Arrow from ``xy0`` to ``xy1``, optionally through the corners ``path``."""
        pts = [xy0, *(path or []), xy1]
        if len(pts) > 2:
            xs, ys = zip(*pts[:-1])
            self.ax.plot(xs, ys, color="0.2", lw=0.6, solid_capstyle="butt", zorder=2)
        self.ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                         arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.12",
                                         lw=0.6, color="0.2", shrinkA=0, shrinkB=0))
        if text is not None:
            (xa, ya), (xb, yb) = pts[-2], pts[-1]
            self.ax.text((xa + xb) / 2, max(ya, yb) + 0.03, text, ha="center", va="bottom",
                         fontsize=paper_style.FONT_PT - 1.5)


def _label_example() -> tuple[npt.NDArray[np.uint8], "FrameLabel", list[npt.NDArray[np.bool_]]]:
    """Frame, auto-labels and seat masks of :data:`LABEL_EXAMPLE` (640 x 360).

    Returns
    -------
    rgb : np.ndarray
        (360, 640, 3) uint8 RGB.
    label : FrameLabel
        After the usual filters (:func:`src.model.dataset.split_seats`).
    masks : list of np.ndarray
        (360, 640) bool, one per kept seat.
    """
    from src.model.dataset import SOURCES, split_seats, load_labels
    src = next(s for s in SOURCES if s.labels_dir.name == LABEL_EXAMPLE[0])
    lab = split_seats(next(lb for lb in load_labels(src) if lb.image == LABEL_EXAMPLE[1]))
    bgr = cv2.imread(str(src.frames_dir / lab.image))
    rgb: npt.NDArray[np.uint8] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    stem = Path(lab.image).stem
    masks = [cv2.imread(str(src.labels_dir / "masks" / f"{stem}_{s.index}.png"),
                        cv2.IMREAD_GRAYSCALE) > 127 for s in lab.seats]
    return rgb, lab, masks


def fig_pipeline(out: Path, i: int) -> dict[str, object]:
    """Fig. 3: the offline (labels, training) and online (on the Glide) halves.

    Parameters
    ----------
    out : Path
        Output folder.
    i : int
        Teaser frame index (the online row shows the same frame as Fig. 2).

    Returns
    -------
    dict
        The example frames and the numbers printed in the figure.

    Notes
    -----
    Offline row: one training frame (:data:`LABEL_EXAMPLE`) through the gate, the
    grounding boxes and seat points, the SAM masks, the YOLO cross-check, the peaked
    target (:func:`src.model.dataset.seat_heatmap`) and training. Online row: the
    teaser frame through the model, the BEV projection, the goal region with the
    navigation-function path, and the steering command.
    """
    from src.model.dataset import COMBINED_MIN, seat_heatmap
    from src.model.infer import overlay

    rgb, lab, masks = _label_example()
    H, W = rgb.shape[:2]
    target = seat_heatmap(masks, H, W)
    t, frame, heat, p = online_frame(i)

    cv = Canvas(PAGE_TEXT_IN - 0.02, 2.05)
    iw, ih = 1.04, 1.04 * 9 / 16          # in, a 16:9 thumbnail
    bw = 0.7                              # in, a step box
    x0 = 0.2                              # in, after the row titles
    gap = (cv.w - x0 - 4 * iw - 3 * bw) / 6
    y1, y2 = 1.32, 0.2                    # in, bottom of the offline / online row
    for y, title in ((y1, "offline"), (y2, "on the Glide")):
        cv.ax.text(0.06, y + ih / 2, title, rotation=90, ha="center", va="center",
                   fontsize=paper_style.FONT_PT, fontweight="bold")

    # Offline: frame -> gate -> boxes + points -> masks -> cross-check -> target -> train
    sx, sy = W / lab.width, H / lab.height
    x = x0
    cv.image(rgb, x, y1, iw, ih, "Glide frame")
    xs = [x]
    x += iw + gap
    cv.box(x, y1, bw, ih, f"VLM: any seat?\n$p_\\mathrm{{sit}}={lab.p_sit:.2f}$\n"
                           r"$\geq 0.3$")
    xs.append(x)
    x += bw + gap
    cv.image(rgb, x, y1, iw, ih, "boxes, seat points")
    for k, s in enumerate(lab.seats):
        c = MASK_COLORS[k % len(MASK_COLORS)]
        bx0, by0, bx1, by1 = (s.box[0] * sx, s.box[1] * sy, s.box[2] * sx, s.box[3] * sy)
        cv.ax.add_patch(Rectangle((x + bx0 / W * iw, y1 + ih - by1 / H * ih),
                                  (bx1 - bx0) / W * iw, (by1 - by0) / H * ih,
                                  fill=False, ec=c, lw=0.8, zorder=3))
        cv.ax.plot(x + s.point[0] * sx / W * iw, y1 + ih - s.point[1] * sy / H * ih,
                   marker="o", ms=2.5, color=c, mec="white", mew=0.4, zorder=4)
    xs.append(x)
    x += iw + gap
    tint = rgb.astype(np.float64) / 255 * 0.45 + 0.35
    for k, m in enumerate(masks):
        tint[m] = 0.35 * tint[m] + 0.65 * np.array(
            matplotlib.colors.to_rgb(MASK_COLORS[k % len(MASK_COLORS)]))
    cv.image(tint, x, y1, iw, ih, "SAM 2.1 masks")
    xs.append(x)
    x += iw + gap
    cv.box(x, y1, bw, ih, f"YOLO\ncross-check\n$s\\geq{COMBINED_MIN:g}$")
    xs.append(x)
    x += bw + gap
    cv.image(INFERNO(target)[..., :3], x, y1, iw, ih, "target $S$")
    xs.append(x)
    x += iw + gap
    cv.box(x, y1, bw, ih, "train head\nmasked MSE\n+ ADE-Aff.", fc=TRAINED_FC)
    xs.append(x)
    widths = [iw, bw, iw, iw, bw, iw, bw]
    for a in range(6):
        cv.arrow((xs[a] + widths[a], y1 + ih / 2), (xs[a + 1], y1 + ih / 2))
    x_train = xs[-1]

    # Online: camera -> model -> heatmap -> BEV -> goal + path -> command
    mw = ih * (VIEW_X_M[1] - VIEW_X_M[0]) / (VIEW_Y_M[1] - VIEW_Y_M[0])   # map panel width
    widths2 = [iw, bw, iw, mw, mw, bw]
    gap2 = (cv.w - x0 - sum(widths2)) / 5
    xs2 = [x0]
    for wd in widths2[:-1]:
        xs2.append(xs2[-1] + wd + gap2)
    cam = cv2.resize(frame.rgb, (640, 360), interpolation=cv2.INTER_AREA)
    cv.image(cam, xs2[0], y2, iw, ih, "camera frame")
    cv.box(xs2[1], y2, bw, ih, "AffordGlide\n(YOLO26n\n+ head)", fc=TRAINED_FC)
    hm = cv2.resize(overlay(frame.rgb, heat, alpha=0.6, floor=HEAT_FLOOR), (640, 360),
                    interpolation=cv2.INTER_AREA)
    cv.image(hm, xs2[2], y2, iw, ih, r"heatmap $\hat S$")

    def to_panel(xr: npt.ArrayLike, yr: npt.ArrayLike, px: float
                 ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Robot-frame metres (right, forward) -> canvas inches of the panel at x = px."""
        u = (np.asarray(xr, float) - VIEW_X_M[0]) / (VIEW_X_M[1] - VIEW_X_M[0])
        v = (np.asarray(yr, float) - VIEW_Y_M[0]) / (VIEW_Y_M[1] - VIEW_Y_M[0])
        return px + u * mw, y2 + v * ih

    # BEV: the raster is larger than the view; place it and clip to the panel.
    bimg, _ = bev_heat_rgb(frame, heat)
    (ex0, ex1), (ey0, ey1) = to_panel([BEV_EXTENT[0], BEV_EXTENT[1]],
                                      [BEV_EXTENT[2], BEV_EXTENT[3]], xs2[3])
    im = cv.ax.imshow(bimg, origin="lower", interpolation="nearest",
                      extent=(ex0, ex1, ey0, ey1), zorder=1)
    clip = Rectangle((xs2[3], y2), mw, ih, transform=cv.ax.transData, fill=False, lw=0)
    cv.ax.add_patch(clip)
    im.set_clip_path(clip)
    cv.ax.add_patch(Rectangle((xs2[3], y2), mw, ih, fill=False, lw=0.4, ec="0.3", zorder=3))
    cv.ax.text(xs2[3] + mw / 2, y2 - 0.04, "BEV", ha="center", va="top",
               fontsize=paper_style.FONT_PT - 1)
    rx, ry = to_panel(0.0, 0.0, xs2[3])
    cv.ax.plot(rx, ry, marker="^", color=ROBOT_COLOR, ms=3, ls="", zorder=4)

    view = robot_view(costmap_rgb(p.occupancy, p.seats, p.goals), p)
    cv.image(view, xs2[4], y2, mw, ih, "goal, path", interpolation="nearest")
    pr = to_robot(p.path_xy, p.pose)
    px_, py_ = to_panel(pr[:, 0], pr[:, 1], xs2[4])
    cv.ax.plot(px_, py_, color=PATH_COLOR, lw=0.8, zorder=4)
    rx, ry = to_panel(0.0, 0.0, xs2[4])
    cv.ax.plot(rx, ry, marker="^", color=ROBOT_COLOR, ms=3, ls="", zorder=4)

    cv.box(xs2[5], y2, bw, ih, f"steer\n$\\omega={p.angular_z:+.1f}$\nrad/s")
    texts = [None, None, "+ depth", None, None]
    for a in range(5):
        cv.arrow((xs2[a] + widths2[a], y2 + ih / 2), (xs2[a + 1], y2 + ih / 2), texts[a])
    # Trained weights: down from the training box, left above the online row, into the model.
    ym = (y2 + ih + y1) / 2 + 0.02
    cv.arrow((x_train + bw / 2, y1), (xs2[1] + bw / 2, y2 + ih),
             path=[(x_train + bw / 2, ym), (xs2[1] + bw / 2, ym)])
    cv.ax.text((x_train + xs2[1] + bw) / 2, ym - 0.03, "trained weights", ha="center",
               va="top", fontsize=paper_style.FONT_PT - 1.5)
    cv.finish()
    paper_style.save(cv.fig, out / "fig_pipeline")
    plt.close(cv.fig)
    return {"label_example": LABEL_EXAMPLE[1], "p_sit": round(lab.p_sit, 3),
            "seats": [s.label for s in lab.seats], "online_frame": i,
            "angular_z_rps": round(p.angular_z, 2)}


def trainable_params(ckpt: Path = CKPT) -> int:
    """Parameters of the checkpoint outside the frozen YOLO26n (the trained head)."""
    import torch     # only needed here
    sd = torch.load(ckpt, map_location="cpu")
    return int(sum(v.numel() for k, v in sd.items()
                   if not k.startswith("_feature_extractor") and v.is_floating_point()))


def fig_arch(out: Path, i: int) -> dict[str, object]:
    """Fig. 4: AffordGlide, the frozen YOLO26n and the trained head (column width).

    Parameters
    ----------
    out : Path
        Output folder.
    i : int
        Teaser frame index, for the input and output thumbnails.

    Returns
    -------
    dict
        Trainable parameter count.

    Notes
    -----
    Shapes are for the padded 640 x 384 input: P3, P4, P5 at strides 8, 16, 32
    (48 x 80, 24 x 40, 12 x 20) with 64, 128, 256 channels; each to 256 channels by a
    1 x 1 convolution, P4 and P5 upsampled (nearest) to 48 x 80, concatenated (768),
    3 x 3 conv 768 + SiLU, 3 x 3 conv to 1 channel, bilinear x8 to 384 x 640.
    """
    _, frame, heat, _ = online_frame(i)
    n_par = trainable_params()

    cv = Canvas(PAGE_COLUMN_IN - 0.02, 1.62)
    fs = paper_style.FONT_PT - 1.5
    # Input thumbnail
    tw, th = 0.5, 0.5 * 9 / 16
    cam = cv2.resize(frame.rgb, (320, 180), interpolation=cv2.INTER_AREA)
    ymid = 0.85
    cv.image(cam, 0.0, ymid - th / 2, tw, th)
    cv.ax.text(tw / 2, ymid - th / 2 - 0.03, "$\\mathbf{x}$\n384$\\times$640", ha="center",
               va="top", fontsize=fs)
    # Frozen detector
    fx, fw, fy0, fy1 = 0.62, 0.52, 0.25, 1.45
    cv.box(fx, fy0, fw, fy1 - fy0, "YOLO26n\nbackbone\n+ neck\n(frozen)", fc=FROZEN_FC,
           fontsize=fs)
    cv.arrow((tw, ymid), (fx, ymid))
    # Pyramid levels -> 1x1 convs -> upsampling
    levels = [("$F_3$", 64, "48$\\times$80", None), ("$F_4$", 128, "24$\\times$40", 2),
              ("$F_5$", 256, "12$\\times$20", 4)]
    ys = [1.25, 0.85, 0.45]
    cx, cw = 1.6, 0.36              # 1x1 conv boxes
    ux, uw = 2.04, 0.22             # upsampling boxes
    kx, kw = 2.34, 0.14             # concat bar
    bh = 0.2
    for (name, ch, hw, up), y in zip(levels, ys):
        cv.arrow((fx + fw, y), (cx, y))
        cv.ax.text((fx + fw + cx) / 2, y + 0.03, f"{name} {ch}", ha="center", va="bottom",
                   fontsize=fs)
        cv.ax.text((fx + fw + cx) / 2, y - 0.03, hw, ha="center", va="top", fontsize=fs - 0.5,
                   color="0.35")
        cv.box(cx, y - bh / 2, cw, bh, "1$\\times$1, 256", fc=TRAINED_FC, fontsize=fs)
        if up is None:
            cv.arrow((cx + cw, y), (kx, y))
        else:
            cv.arrow((cx + cw, y), (ux, y))
            cv.box(ux, y - bh / 2, uw, bh, f"$\\uparrow${up}", fc=STEP_FC, fontsize=fs)
            cv.arrow((ux + uw, y), (kx, y))
    cv.box(kx, ys[-1] - bh / 2, kw, ys[0] - ys[-1] + bh, "", fc=STEP_FC)
    cv.ax.text(kx + kw / 2, ymid, "concat  768$\\times$48$\\times$80", rotation=90,
               ha="center", va="center", fontsize=fs)
    # Head: 3x3 conv 768 + SiLU -> 3x3 conv 1 -> bilinear x8, stacked downwards
    hx, hw_ = 2.6, 0.5
    hys = [1.25, 0.9, 0.55]
    texts = ["3$\\times$3, 768\nSiLU", "3$\\times$3, 1", "bilinear\n$\\uparrow$8"]
    fcs = [TRAINED_FC, TRAINED_FC, STEP_FC]
    hb = 0.24
    cv.arrow((kx + kw, hys[0]), (hx, hys[0]))
    for k, (y, tx, fc) in enumerate(zip(hys, texts, fcs)):
        cv.box(hx, y - hb / 2, hw_, hb, tx, fc=fc, fontsize=fs)
        if k:
            cv.arrow((hx + hw_ / 2, hys[k - 1] - hb / 2), (hx + hw_ / 2, y + hb / 2))
    # Output thumbnail under the head
    ox = hx + hw_ / 2 - tw / 2
    oy = 0.03
    hm = INFERNO(np.clip(cv2.resize(heat, (320, 180), interpolation=cv2.INTER_AREA), 0, 1))
    cv.arrow((hx + hw_ / 2, hys[-1] - hb / 2), (hx + hw_ / 2, oy + th))
    cv.image(hm[..., :3], ox, oy, tw, th)
    cv.ax.text(ox - 0.04, oy + th / 2, "$\\hat S$", ha="right", va="center", fontsize=fs + 0.5)
    # Trained part: dashed outline and parameter count
    cv.ax.add_patch(Rectangle((cx - 0.05, 0.33), hx + hw_ + 0.05 - (cx - 0.05), 1.2,
                              fill=False, ls=(0, (3, 2)), lw=0.5, ec="#2f6fd6", zorder=1))
    cv.ax.text(cx - 0.02, 1.5, f"trained head, {n_par / 1e6:.2f} M parameters",
               ha="left", va="top", fontsize=fs, color="#2f6fd6")
    cv.finish()
    paper_style.save(cv.fig, out / "fig_arch")
    plt.close(cv.fig)
    return {"trainable_params": n_par}


def compare_rows(set_name: str, images: list[str]
                 ) -> list[dict[str, npt.NDArray | str]]:
    """Frame, target and the three models' maps for chosen frames of one set.

    Parameters
    ----------
    set_name : str
        ``"validation"`` or ``"bench"`` (:func:`demos.compare_ooal.eval_set`).
    images : list of str
        Frame file names (``FrameLabel.image``), in the order wanted.

    Returns
    -------
    list of dict
        Per frame: ``image``, ``rgb`` (360, 640, 3) uint8, ``target``, ``valid`` and the
        maps ``ours``, ``ooal`` (336 x 588 input), ``yolo``, each (360, 640) float32
        cropped out of the padded grid.
    """
    import contextlib
    import io

    import torch     # only needed here
    from demos.afford.evaluate import (FINAL, RUNS, YOLO_CLASSES, YOLO_CONF, load_run,
                                       yolo_map)
    from demos.compare_ooal import eval_set, ooal_maps
    from src.model.dataset import SeatHeatmapDataset
    from ultralytics import YOLO

    labs = eval_set(set_name)
    idx = [next(k for k, lab in enumerate(labs) if lab.image == im) for im in images]
    ooal = ooal_maps(set_name, labs, (336, 588), False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_run(next(r for r in RUNS if r.name == FINAL), dev)
    with contextlib.redirect_stdout(io.StringIO()):
        yolo = YOLO("yolo26n.pt")
    ds = SeatHeatmapDataset([labs[k] for k in idx])
    out: list[dict[str, npt.NDArray | str]] = []
    for j, k in enumerate(idx):
        img, tgt, valid = ds[j]
        top = (img.shape[1] - 360) // 2          # rows of padding above the frame
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            p = model(img[None].to(dev))[0].float().cpu().numpy()[top:top + 360]
        rgb = ds.images[j]
        det = yolo.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=YOLO_CONF,
                           classes=list(YOLO_CLASSES), verbose=False)[0]
        oo = cv2.resize(ooal[k].astype(np.float32), (640, 360), interpolation=cv2.INTER_LINEAR)
        out.append({"image": labs[k].image, "rgb": rgb,
                    "target": tgt.numpy()[top:top + 360],
                    "valid": valid.numpy()[top:top + 360],
                    "ours": np.clip(p, 0, 1), "ooal": np.clip(oo, 0, 1),
                    "yolo": yolo_map(det, 360, 640)})
    return out


def _heat_panel(ax: plt.Axes, rgb: npt.NDArray[np.uint8], heat: npt.NDArray[np.float32],
                peak: bool = True) -> None:
    """The frame with the heatmap blended in where >= HEAT_FLOOR, and its peak (cyan +).

    Notes
    -----
    ``out = (1 - a) rgb + a inferno(heat)``, ``a = 0.65`` on warm pixels, as
    :func:`src.model.infer.overlay` (which also draws the peak).
    """
    from src.model.infer import overlay
    if peak:
        img = overlay(rgb, heat, alpha=0.65, floor=HEAT_FLOOR)
    else:
        a = np.where(heat >= HEAT_FLOOR, 0.65, 0.0)[..., None]
        img = ((1 - a) * rgb + a * 255 * INFERNO(heat)[..., :3]).astype(np.uint8)
    ax.imshow(img, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


# Qualitative figure (fig:qual): (set, frame, column title). Pinned: the text describes them.
QUAL_FRAMES: tuple[tuple[str, str, str], ...] = (
    ("validation", "rosbag2_alpha_033_2026-11-22_04-59-27_up_t9.1.png", "(a) lounge"),
    ("validation", "rosbag2_alpha_033_2026-11-25_23-29-23_up_t17.7.png", "(b) classroom"),
    ("bench", "rosbag2_alpha_033_2026-11-26_06-57-47_up_t2.0.png", "(c) wall bench*"),
    ("validation", "rosbag2_alpha_033_2026-11-22_04-59-27_up_t46.5.png", "(d) missed label"),
    ("validation", "rosbag2_alpha_033_2026-11-22_04-59-27_up_t93.8.png", "(e) staircase"),
)


def fig_qual(out: Path) -> dict[str, object]:
    """Qualitative figure (fig:qual): the examples of :data:`QUAL_FRAMES` (columns) through target and models (rows).

    Returns
    -------
    dict
        Per example: the frame and each model's peak value.
    """
    rows: list[dict[str, npt.NDArray | str]] = []
    for set_name in dict.fromkeys(s for s, _, _ in QUAL_FRAMES):
        ims = [im for s, im, _ in QUAL_FRAMES if s == set_name]
        rows += compare_rows(set_name, ims)
    by_image = {r["image"]: r for r in rows}
    ex = [by_image[im] for _, im, _ in QUAL_FRAMES]
    kinds = [("target", "auto-label"), ("ours", "ours"), ("ooal", "OOAL"),
             ("yolo", "YOLO box map")]
    w = PAGE_TEXT_IN - 0.02
    lab_w, top_h = 0.16, 0.15              # in: row labels, column titles
    pw = (w - lab_w) / len(ex)
    ph = pw * 9 / 16
    h = top_h + ph * len(kinds)
    fig = plt.figure(figsize=(w, h))
    for r, (key, name) in enumerate(kinds):
        y0 = (h - top_h - (r + 1) * ph + 0.02) / h
        for c, row in enumerate(ex):
            ax = fig.add_axes(((lab_w + c * pw + 0.02) / w, y0, (pw - 0.04) / w,
                               (ph - 0.04) / h))
            _heat_panel(ax, row["rgb"], row[key], peak=key != "target")    # type: ignore[arg-type]
            if r == 0:
                ax.set_title(QUAL_FRAMES[c][2], fontsize=paper_style.FONT_PT, pad=2)
        fig.text(0.5 * lab_w / w, y0 + 0.5 * (ph - 0.04) / h, name, rotation=90,
                 ha="center", va="center", fontsize=paper_style.FONT_PT)
    paper_style.save(fig, out / "fig_qual")
    plt.close(fig)
    return {"examples": [{"image": r["image"],
                          **{k: round(float(r[k].max()), 2) for k, _ in kinds[1:]}}
                         for r in ex]}


# Live-run figure (fig:live, Dec 3): a screen recording of the link viewer (demos/link_demo.sh),
# 10 fps, 2800 x 2200, four panels. Downloaded from the Drive folder "Planner Previews"
# into LIVE_DIR. Pinned frames: approaching the armchairs in a hallway lounge.
LIVE_DIR: Path = ROOT / "data" / "videos" / "live_1203"
LIVE_CLIP: str = "link_2026-12-03_17-53-53.mp4"
LIVE_FRAMES: tuple[int, ...] = (268, 402, 536)
LIVE_FPS: float = 10.0
# Panels in the 2800 x 2200 recording, (x0, x1, y0, y1) px: the color frame with the
# heatmap (the planner's input) and the planner preview (cost-to-goal D, path, heading).
LIVE_HEAT_PX: tuple[int, int, int, int] = (6, 1388, 178, 957)
LIVE_PLAN_PX: tuple[int, int, int, int] = (1579, 2626, 44, 1091)


def fig_live(out: Path) -> dict[str, object]:
    """Live-run figure (fig:live): stills of the live Dec 3 run, heatmap over planner, one column per moment.

    Returns
    -------
    dict
        The clip, frames and their times (s from the clip start).
    """
    cap = cv2.VideoCapture(str(LIVE_DIR / LIVE_CLIP))
    if not cap.isOpened():
        raise FileNotFoundError(f"{LIVE_DIR / LIVE_CLIP}: download it from the Drive folder "
                                "'Planner Previews'")
    shots: list[tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]] = []
    for k in LIVE_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"{LIVE_CLIP}: no frame {k}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x0, x1, y0, y1 = LIVE_HEAT_PX
        heat = rgb[y0:y1, x0:x1]
        x0, x1, y0, y1 = LIVE_PLAN_PX
        plan = rgb[y0:y1, x0:x1]
        shots.append((cv2.resize(heat, (heat.shape[1] // 2, heat.shape[0] // 2),
                                 interpolation=cv2.INTER_AREA),
                      cv2.resize(plan, (plan.shape[1] // 2, plan.shape[0] // 2),
                                 interpolation=cv2.INTER_AREA)))
    w = PAGE_COLUMN_IN - 0.02
    n = len(shots)
    gap, top_h = 0.05, 0.14               # in
    pw = (w - gap * (n - 1)) / n
    hh = pw * shots[0][0].shape[0] / shots[0][0].shape[1]
    ph = pw * shots[0][1].shape[0] / shots[0][1].shape[1]
    h = top_h + hh + gap + ph
    fig = plt.figure(figsize=(w, h))
    for c, ((heat, plan), k) in enumerate(zip(shots, LIVE_FRAMES)):
        x = c * (pw + gap) / w
        a1 = fig.add_axes((x, (ph + gap) / h, pw / w, hh / h))
        a1.imshow(heat, interpolation="bilinear")
        a1.set_title(f"$t$ = {k / LIVE_FPS:.1f} s", fontsize=paper_style.FONT_PT, pad=2)
        a2 = fig.add_axes((x, 0.0, pw / w, ph / h))
        a2.imshow(plan, interpolation="bilinear")
        for a in (a1, a2):
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.4)
    paper_style.save(fig, out / "fig_live")
    plt.close(fig)
    return {"clip": LIVE_CLIP, "frames": list(LIVE_FRAMES),
            "t_s": [round(k / LIVE_FPS, 1) for k in LIVE_FRAMES]}


# Table I: scene of each recording (from demos/README.md "Rosbag descriptions" for the
# bags; videos described from their frames). Video recordings are marked (v).
SCENES: dict[str, str] = {
    "2026-07-10-10-37-29": "Lab, office chairs (v)",
    "rosbag2_640x360_1fps_10s_20260714_152637": "Test clip, 1\\,fps (v)",
    "rosbag2_alpha_033_2026-11-21_08-27-30": "Hall, wooden wall benches (v)",
    "rosbag2_alpha_033_2026-11-21_08-29-39": "Lounge / cafe",
    "rosbag2_alpha_033_2026-11-22_04-59-27": "Atrium lounge (night)",
    "rosbag2_alpha_033_2026-11-23_01-19-36": "Hallways, benches (v)",
    "rosbag2_alpha_033_2026-11-25_22-59-16": "Office, stationary",
    "rosbag2_alpha_033_2026-11-25_23-22-25": "Lecture hall",
    "rosbag2_alpha_033_2026-11-25_23-23-59": "Lecture hall (repeat)",
    "rosbag2_alpha_033_2026-11-25_23-26-22": "Hallways, atrium, cafe",
    "rosbag2_alpha_033_2026-11-25_23-29-23": "Classroom",
    "rosbag2_alpha_033_2026-11-25_23-31-19": "Atrium armchair",
    "rosbag2_alpha_033_2026-11-25_23-32-14": "Outdoor colonnade",
    "rosbag2_alpha_033_2026-11-26_03-56-45": "Lab, office chairs",
    "rosbag2_alpha_033_2026-11-26_06-55-19": "Lobby, built-in bench",
    "rosbag2_alpha_033_2026-11-26_06-56-56": "Hall, wooden wall benches",
    "rosbag2_alpha_033_2026-11-26_06-57-47": "Hall, wooden wall bench",
    "rosbag2_alpha_033_2026-11-26_06-58-34": "Wooden bench close-up",
    "rosbag2_alpha_033_2026-11-26_07-05-40": "Entrance, steel pillar benches",
    "rosbag2_alpha_033_2026-11-26_07-06-39": "Entrance, steel benches (repeat)",
}
# Bench recordings with seat frames, for Table IV.
BENCH_RECS: dict[str, str] = {
    "rosbag2_alpha_033_2026-11-26_06-56-56": "Wooden wall benches",
    "rosbag2_alpha_033_2026-11-26_06-57-47": "Wooden wall bench",
    "rosbag2_alpha_033_2026-11-26_07-05-40": "Steel pillar benches",
    "rosbag2_alpha_033_2026-11-26_07-06-39": "Steel benches (repeat)",
}


def _rec_short(rec: str) -> str:
    """``rosbag2_alpha_033_2026-11-25_23-29-23`` -> ``11-25 23:29``; videos by date."""
    import re
    m = re.search(r"2026-(\d\d)-(\d\d)[_-](\d\d)-(\d\d)", rec)
    if m:
        return f"{m[1]}-{m[2]} {m[3]}:{m[4]}"
    m = re.search(r"2026(\d\d)(\d\d)_(\d\d)(\d\d)", rec)
    return f"{m[1]}-{m[2]} {m[3]}:{m[4]}" if m else rec


def table_data(out: Path) -> dict[str, object]:
    """Table I: every recording used, its scene, usable frames, seat frames and split.

    Returns
    -------
    dict
        Totals per split.
    """
    from collections import Counter

    from src.model.dataset import VAL_RECORDINGS, load_sources
    kept, dropped = load_sources(camera="up")
    n = Counter(lab.recording for lab in kept)
    s = Counter(lab.recording for lab in kept if lab.seats)
    lines = [r"\begin{tabular}{@{}llrrc@{}}", r"\toprule",
             r"Recording & Scene & Frames & Seats & Split \\", r"\midrule"]
    for rec in sorted(n, key=_rec_short):
        split = "test" if rec in VAL_RECORDINGS else "train"
        lines.append(f"{_rec_short(rec)} & {SCENES.get(rec, rec)} & {n[rec]:,} & {s[rec]:,} "
                     f"& {split} \\\\")
    tot = {sp: [sum(n[r] for r in n if (r in VAL_RECORDINGS) == (sp == "test")),
                sum(s[r] for r in n if (r in VAL_RECORDINGS) == (sp == "test"))]
           for sp in ("train", "test")}
    lines += [r"\midrule",
              f"\\multicolumn{{2}}{{@{{}}l}}{{Training ({len(n) - len(VAL_RECORDINGS)} "
              f"recordings)}} & {tot['train'][0]:,} & {tot['train'][1]:,} & \\\\",
              f"\\multicolumn{{2}}{{@{{}}l}}{{Test ({len(VAL_RECORDINGS)} recordings)}} & "
              f"{tot['test'][0]:,} & {tot['test'][1]:,} & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (out / "table_data.tex").write_text("\n".join(lines) + "\n")
    return {"recordings": len(n), "frames": len(kept), "seat_frames": sum(s.values()),
            "train": tot["train"], "test": tot["test"], "dropped": dict(dropped)}


def _f2(x: float) -> str:
    """Two decimals, no leading zero issues for LaTeX."""
    return f"{x:.2f}"


def table_main(out: Path, sc: dict[str, dict[str, object]]) -> dict[str, object]:
    """Table II: ours vs. baselines on the held-out recordings.

    Returns
    -------
    dict
        The table's numbers plus peak hit per held-out recording.
    """
    from demos.afford.evaluate import FINAL, GLIDE_ONLY, YOLO_NAME
    v = sc["validation"]
    models: dict[str, dict] = v["models"]          # type: ignore[assignment]
    rows = [(FINAL, "Mine, Glide + ADE"), (GLIDE_ONLY, "Mine, Glide only"),
            (YOLO_NAME, "COCO YOLO26n boxes"), ("OOAL 336x588", r"OOAL, $336\times588$"),
            ("OOAL 224x224", r"OOAL, $224\times224$")]
    best = {k: max(models[m][k] for m, _ in rows)
            for k in ("peak_hit", "frame_auroc", "pixel_ap", "best_iou")}

    def cell(m: str, k: str) -> str:
        x = models[m][k]
        return f"\\textbf{{{_f2(x)}}}" if round(x, 2) == round(best[k], 2) else _f2(x)

    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Model & Hit & AUROC & AP & IoU & Loss \\", r"\midrule"]
    for m, name in rows:
        lines.append(f"{name} & {cell(m, 'peak_hit')} & {cell(m, 'frame_auroc')} & "
                     f"{cell(m, 'pixel_ap')} & {cell(m, 'best_iou')} & "
                     f"{_f2(models[m]['loss_vs_zero'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_main.tex").write_text("\n".join(lines) + "\n")
    per_rec = {name: {_rec_short(r): [h, k] for r, (h, k) in models[m]["rec_hits"].items()}
               for m, name in rows}
    return {"n_frames": v["n_frames"], "n_seat": v["n_seat"],
            "rows": {name: {k: round(models[m][k], 3) for k in
                            ("peak_hit", "frame_auroc", "pixel_ap", "best_iou", "best_iou_t",
                             "loss_vs_zero", "seat_peak", "empty_peak")}
                     for m, name in rows},
            "peak_hit_per_recording": per_rec}


def table_ablation(out: Path, sc: dict[str, dict[str, object]]) -> dict[str, object]:
    """Table III: every run in order, scored on the same held-out frames (+ bench hit).

    Runs of one sweep (``Run.group``) share a row showing the range over the sweep.
    """
    from demos.afford.evaluate import RUNS
    v: dict[str, dict] = sc["validation"]["models"]     # type: ignore[assignment]
    b: dict[str, dict] = sc["bench"]["models"]          # type: ignore[assignment]
    rows: list[tuple[str, list[str]]] = []
    for r in RUNS:
        if r.group and rows and rows[-1][0] == r.change:
            rows[-1][1].append(r.name)
        else:
            rows.append((r.change, [r.name]))

    # Best value of each column at the printed precision: highest, except the loss ratio.
    cols = [("peak_hit", v, max), ("pixel_ap", v, max), ("best_iou", v, max),
            ("loss_vs_zero", v, min), ("peak_hit", b, max)]
    best = [round(pick(src[n][k] for r in RUNS for n in [r.name]), 2)
            for k, src, pick in cols]

    def rng(names: list[str], c: int) -> str:
        """The row's value (range over a sweep), bold if it reaches the column's best."""
        k, src, pick = cols[c]
        xs = [src[n][k] for n in names]
        lo, hi = _f2(min(xs)), _f2(max(xs))
        txt = lo if lo == hi else f"{lo}--{hi}"
        return f"\\textbf{{{txt}}}" if round(pick(xs), 2) == best[c] else txt

    lines = [r"\begin{tabular}{@{}r@{\ }lccccc@{}}", r"\toprule",
             r" & Change & Hit & AP & IoU & Loss & Bench \\", r"\midrule"]
    info = []
    for k, (change, names) in enumerate(rows, 1):
        lines.append(f"{k} & {change} & " + " & ".join(rng(names, c) for c in range(5))
                     + r" \\")
        info.append({"row": k, "runs": names,
                     **{f"val_{m}": [round(v[n][m], 3) for n in names]
                        for m in ("peak_hit", "pixel_ap", "best_iou", "loss_vs_zero",
                                  "frame_auroc")},
                     "bench_peak_hit": [round(b[n]["peak_hit"], 3) for n in names]})
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_ablation.tex").write_text("\n".join(lines) + "\n")
    return {"rows": info}


def table_bench(out: Path, sc: dict[str, dict[str, object]]) -> dict[str, object]:
    """Table IV: peak hit per bench recording (11-26; training data from row 6 on)."""
    from demos.afford.evaluate import FINAL, GLIDE_ONLY, YOLO_NAME
    models: dict[str, dict] = sc["bench"]["models"]     # type: ignore[assignment]
    cols = [("2026-11-28_with_1125", "Before"), (GLIDE_ONLY, "Glide"), (FINAL, "+ADE"),
            (YOLO_NAME, "YOLO"), ("OOAL 336x588", "OOAL")]
    lines = [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
             " & " + " & ".join(c for _, c in cols) + r" \\", r"\midrule"]
    info: dict[str, dict[str, list[int]]] = {}
    for rec, name in BENCH_RECS.items():
        cells = []
        for m, c in cols:
            h, k = models[m]["rec_hits"][rec]
            cells.append(_f2(h / k))
            info.setdefault(name, {})[c] = [h, k]
        k_seat = models[FINAL]["rec_hits"][rec][1]
        lines.append(f"{name} ({k_seat}) & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", "All (" + str(sc["bench"]["n_seat"]) + ") & "
              + " & ".join(_f2(models[m]["peak_hit"]) for m, _ in cols) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    (out / "table_bench.tex").write_text("\n".join(lines) + "\n")
    return {"per_recording": info,
            "all": {c: round(models[m]["peak_hit"], 3) for m, c in cols}}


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
    ap.add_argument("--rescore", action="store_true",
                    help="re-run the evaluation (demos/afford/evaluate.py) instead of "
                         "reading data/afford_eval/scores.json")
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
    results["pipeline"] = fig_pipeline(args.out, i)
    print("pipeline:", results["pipeline"])
    results["arch"] = fig_arch(args.out, i)
    print("arch:", results["arch"])
    from demos.afford.evaluate import load_scores
    sc = load_scores(args.rescore)
    results["data"] = table_data(args.out)
    results["main"] = table_main(args.out, sc)
    results["ablation"] = table_ablation(args.out, sc)
    results["bench"] = table_bench(args.out, sc)
    results["qual"] = fig_qual(args.out)
    results["live"] = fig_live(args.out)
    for k in ("data", "main", "ablation", "bench", "qual", "live"):
        print(f"{k}:", results[k])
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
