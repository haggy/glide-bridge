"""Render an OccupancyGrid costmap (plus the robot and marked cells) as an RGB image.

Used by the live viewer (``glide_bridge.ros.viewer --costmap``), which needs plain RGB
arrays it can hand to ``imshow``. No ROS here: the viewer converts the messages.

Examples
--------
::

    PYTHONPATH=. uv run python -m src.nav.costmap_view data/nav/dev_samples/1
    # -> data/plots/costmap_view_check.png: costmap | costmap with bev2costmap's hot cells
    #    | navigation field toward those cells (navfn_image)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import numpy.typing as npt

from src.nav.navfn import LETHAL, Steer

UNKNOWN_RGB: tuple[int, int, int] = (128, 128, 128)
HOT_RGB: tuple[int, int, int] = (0, 255, 255)        # cyan
ROBOT_RGB: tuple[int, int, int] = (255, 40, 40)
ROBOT_RADIUS_M: float = 0.2                          # as in src/nav/synthetic_costmap.py
PATH_RGB: tuple[int, int, int] = (65, 105, 225)      # royalblue, as in demos/navfn_demo.py
FIELD_ARROW_RGB: tuple[int, int, int] = (217, 217, 217)
BLOCKED_RGB: tuple[int, int, int] = (200, 200, 200)
NO_GOAL_RGB: tuple[int, int, int] = (0, 0, 0)        # "cold": the far end of magma_r
_MAGMA_R = matplotlib.colormaps["magma_r"]

# OccupancyGrid value -> RGB: index = value + 1, so -1 (unknown) is entry 0.
_LUT: np.ndarray = np.zeros((102, 3), np.uint8)
_LUT[0] = UNKNOWN_RGB
_LUT[1:] = (matplotlib.colormaps["viridis"](np.linspace(0, 1, 101))[:, :3] * 255).astype(np.uint8)


def costmap_image(occupancy: np.ndarray, origin: np.ndarray, resolution: float,
                  pose: np.ndarray | None = None, hot: np.ndarray | None = None,
                  scale: int = 3) -> np.ndarray:
    """Draw a costmap with odom +y up, optionally with the robot and highlighted cells.

    Parameters
    ----------
    occupancy : np.ndarray
        (H, W) int8 OccupancyGrid values: -1 unknown (gray), 0 free .. 100 lethal
        (viridis, purple -> yellow). Row = odom y, col = odom x.
    origin : np.ndarray
        (2,) odom position (m) of the corner of cell [0, 0].
    resolution : float
        Cell size, m.
    pose : np.ndarray, optional
        (3,) robot x (m), y (m), yaw (rad, CCW from +x) in odom. Drawn as a red circle of
        the robot's radius with a 0.6 m heading arrow.
    hot : np.ndarray, optional
        (H, W) bool cells to paint cyan, e.g. ``altered == HEAT_PLACEHOLDER_VAL``.
    scale : int
        Display pixels per cell (nearest-neighbour), so the overlays stay legible.

    Returns
    -------
    np.ndarray
        (H * scale, W * scale, 3) uint8 RGB, row 0 at the top (+y up, +x right).

    Notes
    -----
    Values outside -1..100 (e.g. a placeholder that ``hot`` didn't cover) are drawn as
    unknown. A continuous cell coordinate ``c = (x - origin_x) / res`` maps to display
    column ``c * scale``; rows are flipped: ``(H - r) * scale``.
    """
    h, w = occupancy.shape
    idx: np.ndarray = occupancy.astype(np.int16) + 1
    idx = np.where((idx >= 0) & (idx <= 101), idx, 0)
    img: np.ndarray = _LUT[idx]                                       # (H, W, 3)
    if hot is not None:
        img[hot] = HOT_RGB
    img = np.ascontiguousarray(img[::-1])                             # +y up
    img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    if pose is not None:
        x, y, yaw = (float(v) for v in pose[:3])
        c = (x - origin[0]) / resolution * scale
        r = (h - (y - origin[1]) / resolution) * scale
        rad = max(int(round(ROBOT_RADIUS_M / resolution * scale)), 2)
        arrow = 0.6 / resolution * scale
        tip = (int(round(c + arrow * math.cos(yaw))), int(round(r - arrow * math.sin(yaw))))
        centre = (int(round(c)), int(round(r)))
        cv2.circle(img, centre, rad, ROBOT_RGB, 2, cv2.LINE_AA)
        cv2.arrowedLine(img, centre, tip, ROBOT_RGB, 2, cv2.LINE_AA, tipLength=0.25)
    return img


def navfn_image(
        D: npt.NDArray[np.float64],
        grad: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
        origin: npt.NDArray[np.float64],
        resolution: float,
        pose: npt.NDArray[np.float64],
        cmd: Steer,
        occupancy: npt.NDArray[np.int8] | None = None,
        scale: int = 3,
        arrow_every: int = 6,
    ) -> npt.NDArray[np.uint8]:
    """Draw a navigation field like panel 3 of ``demos/navfn_demo.py``, as an RGB image.

    Parameters
    ----------
    D : npt.NDArray[np.float64]
        (H, W) cost-to-goal from :func:`src.nav.navfn.cost_to_goal`, cost-weighted m;
        ``inf`` (no goal reachable or blocked) is drawn white, like the demo's masked cells;
        if no cell reaches a goal (no hot cells in view) the whole field is black instead
        ("cold", the far end of the colour scale) with the message in white.
    grad : tuple of npt.NDArray[np.float64]
        ``(gu, gv)`` from :func:`src.nav.navfn.gradient`; ``-grad`` is drawn as light gray
        arrows every ``arrow_every`` cells (not on goal cells).
    origin : npt.NDArray[np.float64]
        (2,) odom position (m) of the corner of cell [0, 0].
    resolution : float
        Cell size, m.
    pose : npt.NDArray[np.float64]
        (3,) robot x (m), y (m), yaw (rad): red circle + yaw arrow.
    cmd : Steer
        From :func:`src.nav.navfn.steer`: the lookahead path and desired heading are drawn
        blue, and ``angular.z``, the heading error and ``D`` at the robot are printed.
    occupancy : npt.NDArray[np.int8], optional
        (H, W) costmap the field was computed on. If given, blocked cells (lethal, or
        ``bev2costmap``'s placeholder) are drawn light gray instead of white, so the
        room's layout stays visible when no goal is in view.
    scale : int
        Display pixels per cell.
    arrow_every : int
        Spacing of the gradient arrows, cells.

    Returns
    -------
    npt.NDArray[np.uint8]
        (H * scale, W * scale, 3) RGB, +y up (same geometry as :func:`costmap_image`).

    Notes
    -----
    Colour = ``magma_r(D / max finite D)``: goals (D = 0) pale, far cells dark.
    """
    h, w = D.shape
    finite: npt.NDArray[np.bool_] = np.isfinite(D)
    d_max = float(D[finite].max()) if finite.any() else 1.0
    norm: npt.NDArray[np.float64] = np.where(finite, D, 0.0) / max(d_max, 1e-9)
    img: npt.NDArray[np.uint8] = (_MAGMA_R(norm)[..., :3] * 255).astype(np.uint8)
    no_goal = not finite.any()
    img[~finite] = NO_GOAL_RGB if no_goal else (255, 255, 255)   # cold = nowhere to go
    if occupancy is not None:
        img[(occupancy >= LETHAL) | (occupancy < -1)] = BLOCKED_RGB
    img = np.ascontiguousarray(img[::-1])                             # +y up
    img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    def to_px(x: float, y: float) -> tuple[int, int]:
        return (int(round((x - origin[0]) / resolution * scale)),
                int(round((h - (y - origin[1]) / resolution) * scale)))

    gu, gv = grad
    half = 0.4 * arrow_every * scale                                  # arrow length, px
    for r in range(arrow_every // 2, h, arrow_every):
        for c in range(arrow_every // 2, w, arrow_every):
            u, v = -gu[r, c], -gv[r, c]
            n = math.hypot(u, v)
            if not finite[r, c] or D[r, c] <= 0 or n < 1e-9:
                continue
            cx, cy = (c + 0.5) * scale, (h - r - 0.5) * scale
            dx, dy = half * u / n, -half * v / n                      # image y is down
            cv2.arrowedLine(img, (int(cx - dx / 2), int(cy - dy / 2)),
                            (int(cx + dx / 2), int(cy + dy / 2)), FIELD_ARROW_RGB, 1,
                            cv2.LINE_AA, tipLength=0.35)
    if len(cmd.path_xy) > 1:
        pts = np.array([to_px(float(x), float(y)) for x, y in cmd.path_xy], np.int32)
        cv2.polylines(img, [pts], False, PATH_RGB, 3, cv2.LINE_AA)
    x, y, yaw = (float(v) for v in pose[:3])
    centre = to_px(x, y)
    rad = max(int(round(ROBOT_RADIUS_M / resolution * scale)), 2)
    cv2.circle(img, centre, rad, ROBOT_RGB, 2, cv2.LINE_AA)
    arrows = [(yaw, 0.5, ROBOT_RGB)] + ([] if no_goal else [(cmd.heading_des, 0.6, PATH_RGB)])
    for ang, length, colour in arrows:
        tip = to_px(x + length * math.cos(ang), y + length * math.sin(ang))
        cv2.arrowedLine(img, centre, tip, colour, 2, cv2.LINE_AA, tipLength=0.25)
    text = (f"angular.z {cmd.angular_z:+.2f} rad/s  err {math.degrees(cmd.heading_error):+.0f} deg"
            f"  D {cmd.cost_here:.2f} m" + ("  ARRIVED" if cmd.arrived else ""))
    if no_goal:
        text = "no goal in view (no hot cells): angular.z 0"
    fg, bg = ((255, 255, 255), (0, 0, 0)) if no_goal else ((0, 0, 0), (255, 255, 255))
    for colour, thick in ((bg, 4), (fg, 1)):                       # outlined, legible anywhere
        cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, thick, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from src.model.bev import HEAT_PLACEHOLDER_VAL, UpFrame, bev, bev2costmap
    from src.nav.dev_sample import load

    s = load(Path(sys.argv[1] if len(sys.argv) > 1 else "data/nav/dev_samples/1"))
    frame = UpFrame(0.0, s.rgb, (s.depth_m * 1000).astype(np.uint16), s.k,
                    s.meta["offsets_ms"]["depth"] / 1000)
    _, (bev_heat,), _ = bev(frame, [s.heat])
    altered = bev2costmap(bev_heat, s.occupancy.copy(), s.resolution, s.pose, s.origin)
    hot = altered == HEAT_PLACEHOLDER_VAL
    from src.nav.navfn import cost_to_goal, gradient, seat_goals, steer, step_costs
    cost = step_costs(altered)
    D = cost_to_goal(cost, seat_goals(hot, cost, s.resolution), s.resolution)
    grad = gradient(D)
    cmd = steer(D, s.origin, s.resolution, s.pose, grad=grad)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(costmap_image(s.occupancy, s.origin, s.resolution, s.pose))
    ax[0].set_title("costmap")
    ax[1].imshow(costmap_image(altered, s.origin, s.resolution, s.pose, hot))
    ax[1].set_title(f"bev2costmap: {int(hot.sum())} hot cells")
    ax[2].imshow(navfn_image(D, grad, s.origin, s.resolution, s.pose, cmd, altered))
    ax[2].set_title("navfn: cost-to-goal + heading")
    out = Path("data/plots/costmap_view_check.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    print(f"saved {out}")
