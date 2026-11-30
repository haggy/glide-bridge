import numpy as np
import numpy.typing as npt
from numpy import pi
import scipy.ndimage as ndi
import math
import json
from pathlib import Path
from src.nav.dev_sample import DevSample, load
from src.model.bev import bev, UpFrame

def rot_matrix(theta_rad):
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([
        [c, s], 
        [-s, c]
    ])

def wrap_yaw(yaw):
    # Returns yaw wrapped to (-pi, pi]
    return math.atan2(math.sin(yaw), math.cos(yaw))

def map_pose_to_grid(pose_xy_yaw: npt.NDArray[np.float32], origin_xy: npt.NDArray[np.float32], resolution: float) -> npt.NDArray[np.float32]:
    return (pose_xy_yaw[:2] - origin_xy) / resolution



def translate_2d(points: npt.NDArray[np.int32], pose_x: float, pose_y: float, pose_yaw: float) -> npt.NDArray[np.int32]:
    R = rot_matrix(wrap_yaw(pose_yaw))
    T = np.array([pose_x, pose_y])
    return (points @ R) + T

def plot_all(s: DevSample, bev_heat: npt.NDArray[np.float32], costmap: npt.NDArray[np.int8]) -> None:
    """Show the BEV heatmap and the costmap side by side in a matplotlib window.

    Parameters
    ----------
    s : DevSample
        Sample the arrays came from; its ``pose``, ``origin`` and ``resolution`` place
        the robot (circle of ``ROBOT_RADIUS``, arrow along the heading) on the costmap.
    bev_heat : np.ndarray
        (200, 200) float BEV heat in [0, 1], NaN where empty. Row = forward (y), col =
        right (x), camera-aligned, 0.05 m cells.
    costmap : np.ndarray
        (140, 140) int8 OccupancyGrid values: -1 unknown, 0 free, 1-98 inflation,
        99 inscribed, 100 lethal. Row = odom y, col = odom x, 0.05 m cells.

    Notes
    -----
    Both grids grow their row index with y, so they are drawn with ``origin="lower"``
    (row 0 at the bottom, +y up). Axes are in cells; multiply by 0.05 for metres.
    Gray = NaN (BEV) or unknown (costmap).

    Robot cell, continuous: ``c = (x - origin_x) / res``, ``r = (y - origin_y) / res``;
    cell ``i`` spans ``[i, i + 1)``, and imshow centres cell ``i`` on ``i``, so it is
    drawn at ``(c - 0.5, r - 0.5)``. Heading arrow: ``(cos yaw, sin yaw)`` (yaw CCW
    from odom +x; wrapping doesn't matter for cos/sin).

    ``import cv2`` (via ``src.model.bev``) points ``QT_QPA_PLATFORM_PLUGIN_PATH`` at
    OpenCV's bundled Qt plugins, which PyQt6 can't load; it is cleared here so the
    QtAgg backend uses PyQt6's own plugins.
    """
    import os
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    import matplotlib.pyplot as plt

    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(12, 5.5))

    heat_cmap = plt.get_cmap("inferno").copy()
    heat_cmap.set_bad("0.5")
    im = ax_b.imshow(np.ma.masked_invalid(bev_heat), cmap=heat_cmap, vmin=0, vmax=1,
                     origin="lower", interpolation="nearest")
    fig.colorbar(im, ax=ax_b, fraction=0.046, label="heat")
    ax_b.set_title(f"BEV heat {bev_heat.shape} (camera frame, +y forward)")
    ax_b.set_xlabel("col (x, right)")
    ax_b.set_ylabel("row (y, forward)")

    cost_cmap = plt.get_cmap("viridis").copy()
    cost_cmap.set_bad("0.5")
    cost: np.ma.MaskedArray = np.ma.masked_less(costmap.astype(np.float64), 0)  # -1 unknown
    im = ax_c.imshow(cost, cmap=cost_cmap, vmin=0, vmax=100,
                     origin="lower", interpolation="nearest")
    fig.colorbar(im, ax=ax_c, fraction=0.046, label="occupancy (0 free, 100 lethal)")
    ax_c.set_title(f"costmap {costmap.shape} (odom frame, axis-aligned)")
    ax_c.set_xlabel("col (odom x)")
    ax_c.set_ylabel("row (odom y)")

    from matplotlib.patches import Circle
    from src.nav.synthetic_costmap import ROBOT_RADIUS
    x, y, yaw = (float(v) for v in s.pose[:3])
    c: float = (x - s.origin[0]) / s.resolution - 0.5        # plot coords, cells
    r: float = (y - s.origin[1]) / s.resolution - 0.5
    rad: float = ROBOT_RADIUS / s.resolution                  # 4 cells
    arrow: float = 0.6 / s.resolution                         # 0.6 m arrow
    ax_c.add_patch(Circle((c, r), rad, fill=False, color="red", lw=2))
    ax_c.arrow(c, r, arrow * math.cos(yaw), arrow * math.sin(yaw), color="red",
               width=0.6, head_width=3, length_includes_head=True)
    ax_c.plot(c, r, "r.", ms=4)
    ax_c.text(c + 2, r - 9, f"robot ({c + 0.5:.1f}, {r + 0.5:.1f})\n"
              f"yaw {math.degrees(wrap_yaw(yaw)):.0f}°", color="red", fontsize=8,
              bbox={"facecolor": "white", "alpha": 0.8, "pad": 1.5, "lw": 0})

    fig.tight_layout()
    plt.show()


def map_2d_to_pose(
        mat_2d: npt.NDArray[np.any], 
        s: DevSample
    ) -> npt.NDArray[np.int32]:
    indices = np.indices(mat_2d.shape).reshape(2, -1)
    indices_t = translate_2d(indices.T, *s.pose).T  # Indices returned in meters
    # Convert to actual points based on the resolution
    indices_t = indices_t / s.resolution
    return np.floor(indices_t).astype(np.int32)

if __name__ == "__main__":
    
    s = load(Path("data/nav/dev_samples/1"))

    # Create BEV from heatmap
    uf = UpFrame(
        t=s.meta["color_stamp_ns"] / 1e6,
        rgb=s.rgb,
        depth_mm=(s.depth_m * 1000).astype(np.uint16),
        k=s.k,
        depth_lag_s=s.meta["offsets_ms"]["depth"] / 1000,
    )

    bev_rgb, bev_heat, floor = bev(uf, [s.heat])
    bev_heat = bev_heat[0]
    costmap = s.occupancy

    # bev_rot = ndi.rotate(bev_heat, angle=np.degrees(s.pose[2]))

    plot_all(s, bev_heat, costmap)
    # bev2cost = translate_2d(xy_points, *pose_xy_yaw)

    # print(f"In grid cells: {np.round(bev2cost)}")
    # print(f"In meters: {np.round(bev2cost) * 0.05}")