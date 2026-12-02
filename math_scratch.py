import numpy as np
import numpy.typing as npt
import math
from pathlib import Path
from src.nav.dev_sample import DevSample, load
from src.model.bev import HEAT_PLACEHOLDER, bev, UpFrame, XLIM, YLIM, bev2costmap, wrap_yaw
from src.nav.synthetic_costmap import CAM_IN_BASE


def plot_all(s: DevSample, bev_heat: npt.NDArray[np.float32], costmap: npt.NDArray[np.int8], altered_costmap: npt.NDArray[np.int8]) -> None:
    """Show RGB | BEV heat on the top row, costmap | altered costmap below.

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
    altered_costmap : np.ndarray
        ``costmap`` after :func:`bev2costmap`: same layout, with hot cells set to
        :data:`HEAT_PLACEHOLDER`. Drawn in a second row under ``costmap``, with those
        cells highlighted in cyan.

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

    from matplotlib.patches import Circle, Patch
    from src.nav.synthetic_costmap import ROBOT_RADIUS

    fig, axd = plt.subplot_mosaic([["rgb", "bev"], ["cost", "alt"]], figsize=(12, 11))
    ax_rgb, ax_b, ax_c, ax_a = axd["rgb"], axd["bev"], axd["cost"], axd["alt"]

    ax_rgb.imshow(s.rgb)                                    # (H, W, 3) uint8, row 0 at top
    ax_rgb.set_title(f"RGB {s.rgb.shape[:2]} (up camera, {s.meta['frame']})")
    ax_rgb.set_xlabel("u (px)")
    ax_rgb.set_ylabel("v (px)")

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

    def draw_costmap(ax: plt.Axes, grid: np.ndarray, title: str) -> None:
        """Occupancy (gray = unknown or placeholder) plus the robot circle and heading."""
        shown: np.ma.MaskedArray = np.ma.masked_less(grid.astype(np.float64), 0)
        im = ax.imshow(shown, cmap=cost_cmap, vmin=0, vmax=100,
                       origin="lower", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, label="occupancy (0 free, 100 lethal)")
        ax.set_title(title)
        ax.set_xlabel("col (odom x)")
        ax.set_ylabel("row (odom y)")

        x, y, yaw = (float(v) for v in s.pose[:3])
        c: float = (x - s.origin[0]) / s.resolution - 0.5        # plot coords, cells
        r: float = (y - s.origin[1]) / s.resolution - 0.5
        rad: float = ROBOT_RADIUS / s.resolution                  # 4 cells
        arrow: float = 0.6 / s.resolution                         # 0.6 m arrow
        ax.add_patch(Circle((c, r), rad, fill=False, color="red", lw=2))
        ax.arrow(c, r, arrow * math.cos(yaw), arrow * math.sin(yaw), color="red",
                 width=0.6, head_width=3, length_includes_head=True)
        ax.plot(c, r, "r.", ms=4)
        ax.text(c + 2, r - 9, f"robot ({c + 0.5:.1f}, {r + 0.5:.1f})\n"
                f"yaw {math.degrees(wrap_yaw(yaw)):.0f}°", color="red", fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.8, "pad": 1.5, "lw": 0})

    draw_costmap(ax_c, costmap, f"costmap {costmap.shape} (odom frame, axis-aligned)")

    # Second row: altered costmap, placeholder cells drawn on top in cyan
    hot: np.ndarray = altered_costmap == HEAT_PLACEHOLDER                 # (140, 140) bool
    draw_costmap(ax_a, altered_costmap,
                 f"altered costmap: {int(hot.sum())} cells = {HEAT_PLACEHOLDER}")
    overlay = np.zeros((*hot.shape, 4))                                   # RGBA
    overlay[hot] = (0.0, 1.0, 1.0, 1.0)                                   # cyan
    ax_a.imshow(overlay, origin="lower", interpolation="nearest")
    rr, cc = np.nonzero(hot)
    ax_a.scatter(cc, rr, s=30, facecolors="none", edgecolors="cyan", lw=0.8)  # visible when sparse
    ax_a.legend(handles=[Patch(color="cyan", label=f"hot (= {HEAT_PLACEHOLDER})"),
                         Patch(color="0.5", label="unknown")], loc="upper right", fontsize=8)

    fig.tight_layout()
    plt.show()



def costmap2world(costmap: npt.NDArray[np.int32], s: DevSample) -> npt.NDArray[np.int32]:
    """
    Translates the costmap coords into the robot-world coordinates
    """
    rows, cols = np.indices(costmap.shape, dtype=np.int32).reshape(2, -1)
    res = s.resolution

    # Place robot in exact center (adjusted later to make it exact)
    y, x = rows - (costmap.shape[1] / 2), cols - (costmap.shape[0] / 2)

    # Transform the points by the robot's pose, ignoring rotation since the
    # costmap is not oriented with the camera (pose=xy_yaw)
    trans_x, trans_y = (s.pose[:2] - s.origin) / res
    y, x = translate_2d(np.vstack([y, x]).T, trans_x, trans_y, pose_yaw=0.).T

    return np.floor(np.vstack([y, x])).astype(int)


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

    # copy: bev2costmap writes into the array it's given, which would alter `costmap` too
    heat_costmap_mask = bev2costmap(bev_heat, s.occupancy.copy(), s.resolution, s.pose, s.origin)

    plot_all(s, bev_heat, costmap, heat_costmap_mask)