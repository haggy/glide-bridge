"""Render an OccupancyGrid costmap (plus the robot and marked cells) as an RGB image.

Used by the live viewer (``glide_bridge.ros.viewer --costmap``), which needs plain RGB
arrays it can hand to ``imshow``. No ROS here: the viewer converts the messages.

Examples
--------
::

    PYTHONPATH=. uv run python -m src.nav.costmap_view data/nav/dev_samples/1
    # -> data/plots/costmap_view_check.png: costmap | costmap with bev2costmap's hot cells
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

UNKNOWN_RGB: tuple[int, int, int] = (128, 128, 128)
HOT_RGB: tuple[int, int, int] = (0, 255, 255)        # cyan
ROBOT_RGB: tuple[int, int, int] = (255, 40, 40)
ROBOT_RADIUS_M: float = 0.2                          # as in src/nav/synthetic_costmap.py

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
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(costmap_image(s.occupancy, s.origin, s.resolution, s.pose))
    ax[0].set_title("costmap")
    ax[1].imshow(costmap_image(altered, s.origin, s.resolution, s.pose, hot))
    ax[1].set_title(f"bev2costmap: {int(hot.sum())} hot cells")
    out = Path("data/plots/costmap_view_check.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    print(f"saved {out}")
