import numpy as np
import numpy.typing as npt
from numpy import pi
import math
import json
from pathlib import Path
from src.nav.dev_sample import DevSample, load
from src.model.bev import bev, UpFrame, XLIM, YLIM, CELL
from src.nav.synthetic_costmap import CAM_IN_BASE

# Marks costmap cells bev2costmap found hot (sittable). Must fit int8 (-128..127) and not
# clash with OccupancyGrid values (-1, 0..100).
HEAT_PLACEHOLDER: int = -100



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


def bev_to_odom(
        mat_2d: npt.NDArray[np.any], 
        s: DevSample,
        skip_rotation: bool = False
    ) -> npt.NDArray[np.float64]:
    """
    Converts BEV coordinates into Robot/ODOM coordinates
    """

    # The indices returned here are already in (metres * resolution) format
    indices = np.indices(mat_2d.shape).reshape(2, -1)

    # shift by the camera position (bottom middle which is +XLIM[0], +YLIM[0])
    # and add the center-cell offset for x (all converted to proper cell resolution)
    x_lim = math.floor(XLIM[0] / s.resolution)
    y_lim = math.floor(YLIM[0] / s.resolution)
    indices[0] = (x_lim + indices[0] + 0.5)
    indices[1] = (y_lim + indices[1])

    # Now we need to convert BEV forward to robot forward in base footprint
    # i.e. The swap converts BEV coordinates (x = right, y = forward) 
    # into the robot's frame (x = forward, y = left)
    # BEV is in the direction of:
    #   forward: +y right: +x left: -x up: height
    # Costmap/base footprint is ROS (REP-103 format)
    #   forward: +x right: -y left: +y up: +z
    x_orig = indices[0].copy()
    cam_x, cam_y = CAM_IN_BASE[0] / s.resolution, CAM_IN_BASE[1] / s.resolution
    indices[0] = indices[1] + cam_x
    indices[1] = -x_orig + cam_y

    (p_x, p_y), p_yaw = s.pose[:2] / s.resolution, s.pose[2]
    
    if skip_rotation:
        p_yaw = 0.0
    
    indices_t = translate_2d(indices.T, p_x, p_y, p_yaw).T

    return indices_t


def odom_to_costmap(
        mat_2d: npt.NDArray[np.any], 
        s: DevSample,
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:

    # Map the localized coords back into MxM square coords (ex. 200x200 (0, 0) ... (199, 199)) 
    robot_x, robot_y = (s.pose[:2] - s.origin) / s.resolution
    mat_2d[0] = np.floor(mat_2d[0] - robot_x)
    mat_2d[1] = np.floor(mat_2d[1] - robot_y)


def bev2costmap(
        bev: npt.NDArray[np.float64], 
        costmap: npt.NDArray[np.int8],
        cell_resolution: float,
        robot_pose: npt.NDArray[np.float64],
        origin: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.int8]:
    """Mark the costmap cells under hot BEV cells with :data:`HEAT_PLACEHOLDER`.

    Every BEV cell centre is moved camera frame -> base_footprint -> odom -> costmap
    cell; cells whose heat is >= :data:`HEAT_PLACEHOLDER` and that land inside the costmap are marked.

    Parameters
    ----------
    bev : np.ndarray
        (ny, nx) float BEV heat in [0, 1], NaN where empty, from
        :func:`src.model.bev.bev`. Camera-aligned: row = forward (y), col = right (x),
        covering ``XLIM`` x ``YLIM`` m with the camera at (x, y) = (0, 0).
    costmap : np.ndarray
        (H, W) int8 OccupancyGrid values, row = odom y, col = odom x. **Modified in
        place** and returned; pass a copy to keep the original.
    cell_resolution : float
        Cell size, m. Must equal the BEV's ``CELL`` (both 0.05 m); the whole
        transform runs in cell units.
    robot_pose : np.ndarray
        (3,) robot pose in odom: x (m), y (m), yaw (rad, CCW from +x, may be unwrapped).
        Take it at the depth stamp, when the BEV points were measured.
    origin : np.ndarray
        (2,) odom position (m) of the corner of costmap cell [0, 0], from the same
        costmap message.

    Returns
    -------
    np.ndarray
        ``costmap`` with hot cells set to :data:`HEAT_PLACEHOLDER`.

    Notes
    -----
    All lengths are divided by ``res = cell_resolution`` so the chain is in cells
    (angles don't scale). For BEV cell (row, col):

    1. Cell centre, camera frame (x right, y forward)::

           x_b = XLIM[0] / res + col + 0.5
           y_b = YLIM[0] / res + row + 0.5

    2. Swap to base_footprint (REP-103: x forward, y left) and add the camera
       mount offset ``CAM_IN_BASE`` (already in base_footprint, so not swapped)::

           bx = y_b + CAM_IN_BASE[0] / res
           by = -x_b + CAM_IN_BASE[1] / res

    3. Rotate by yaw and translate by the robot's costmap cell::

           [cx]   [cos yaw  -sin yaw] [bx]   [(pose_x - origin_x) / res]
           [cy] = [sin yaw   cos yaw] [by] + [(pose_y - origin_y) / res]

    4. ``col = floor(cx)``, ``row = floor(cy)``; keep ``0 <= col < W``,
       ``0 <= row < H``.

    ``CAM_IN_BASE`` is the hand-set (-0.50, 0) m; the TF chain in the dev sample
    gives (-0.454, -0.031) m. The heat threshold (0.6) is fixed for now.
    """
    # BEV cells -> camera-centred cells (x right, y forward)
    # NOTE: BEV cells are already cell resolution so anything in metres
    # needs to be converted
    bev_rows, bev_cols = np.indices(bev.shape, dtype=np.int32).reshape(2, -1)
    res = cell_resolution

    #  a BEV cell isn't a point. 
    # Row r stands for everything from r·0.05 to (r+1)·0.05 m ahead of the camera. 
    # When you send one point per cell through the transform, the fairest 
    # choice is the middle of that range which is why we add the offset here
    x_b = XLIM[0] / res + bev_cols + 0.5
    y_b = YLIM[0] / res + bev_rows + 0.5

    # swap to robot frame (x forward, y left) and add the camera offset (cells)
    # BEV left: -x -- Base footprint: -y
    # BEV forward: +y -- Base Forward: +x
    cam_x, cam_y = CAM_IN_BASE[0] / res, CAM_IN_BASE[1] / res
    x_b_orig = x_b.copy()
    x_b = y_b + cam_x
    y_b = -x_b_orig + cam_y

    pose = robot_pose
    # For future me: Even though the world coordinates are basically limitless, the 
    # origin continues to update with the pose, which bounds the costmap to a well
    # defined size and can only shift the x/y points by a few cells (usually)
    # The following transform handles that small transform correction and rotates
    # all the points by the heading (yaw) of the robot.
    # The result is a BEV heatmap where the points are aligned with the robot offset
    # from the origin, and rotated to match the heading of the bot
    trans_x, trans_y = (pose[:2] - origin) / res
    yaw = pose[2]
    x_c, y_c = translate_2d(np.vstack([x_b, y_b]).T, trans_x, trans_y, yaw).T

    # Floor them so we can index directly 
    x_c, y_c = np.floor(np.vstack([x_c, y_c])).astype(int)

    w_H, w_W = costmap.shape
    bounds_ok = (y_c >= 0) & (y_c <= w_H) & (x_c >= 0) & (x_c <= w_W)
    bev_flat = bev.flatten()

    hot = np.isfinite(bev_flat) & (bev_flat >= 0.6) & bounds_ok
    costmap[y_c[hot], x_c[hot]] = HEAT_PLACEHOLDER

    return costmap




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