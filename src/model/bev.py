"""Bird's-eye view (BEV) of an up-camera frame and a heatmap, from the bag's depth.

Ported from ``model-tests/qwen-autolabel/bev_preview.py`` (same geometry), but the
floor comes from the up camera's own depth: in the 11-22 bag the down camera's depth
has only 88 frames, while up depth is complete.

Examples
--------
::

    uv run python -m src.model.bev 30.0     # BEV of the 11-22 up frame at t = 30.0 s

Notes
-----
Depth (16UC1, mm) is registered to the color camera (same size and K). Points in the
optical frame (x right, y down, z forward), m: ``P = z * K^-1 [u, v, 1]``; lens
distortion ignored. Flying pixels (depth gradient > 5% of depth) and depth outside
0.15 m-:data:`MAX_RANGE` are dropped. Stereo depth error grows with range squared, so
far seats (> ~6 m) land less precisely.

Floor: RANSAC plane on the frame's own points, accepted if it looks like the floor seen
from the robot (camera 0.55-0.85 m above it, pitch -20..+5 deg, >= 8% inliers).
Otherwise :data:`NOMINAL_FLOOR` is used. On the 11-22 bag the up fits give camera
height 0.67 m and pitch -5..-12 deg (camera tilted slightly up), which agrees with the
down camera's fits (0.70 m, ~32 deg down) minus the -38.9 deg mount offset measured on
the 11-21 bag.

BEV axes: x = right, y = forward (camera axis projected on the floor), camera at (0, 0),
cells :data:`CELL` m. RGB keeps the highest point per cell (below 2 m above the floor),
heat the hottest. Cells the camera didn't see stay empty. The up camera's depth often
lags color by 33-65 ms, so moving frames can be off by a few cm.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from glide_bridge.mcap_utils import image_to_numpy, mcap_files, stamp_ns

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
UP_COLOR: str = "/camera_up/color/image_raw_rfps"
UP_DEPTH: str = "/camera_up/depth/image_raw_rfps"
UP_INFO: str = "/camera_up/color/camera_info"
XLIM: tuple[float, float] = (-5.0, 5.0)    # m, right
YLIM: tuple[float, float] = (0.0, 10.0)    # m, forward
CELL: float = 0.05                         # m
MAX_RANGE: float = 10.0                    # m; atrium seats in 11-22 sit 5-10 m away
NOMINAL_FLOOR: tuple[float, float] = (-7.5, 0.67)   # (pitch down deg, camera height m)
# URDF chain (glide_alpha_base.urdf.xacro): stem pitched back 0.85 rad from the base top,
# cameras ~0.30 m up the stem -> ~0.5 m behind the wheel axle, ~0.63-0.67 m high.
CAM_IN_BASE: tuple[float, float] = (-0.50, 0.0)
# Marks costmap cells bev2costmap found hot (sittable). Must fit int8 (-128..127) and not
# clash with OccupancyGrid values (-1, 0..100).
HEAT_PLACEHOLDER_VAL: int = -100
HEAT_THRESH: float = 0.6

@dataclass
class UpFrame:
    """One up-camera color frame with its nearest depth frame."""

    t: float               # s since the first up color frame (log time), as in frame names
    rgb: np.ndarray        # (H, W, 3) uint8 RGB, as recorded
    depth_mm: np.ndarray   # (H, W) uint16 mm, 0 = no reading
    k: np.ndarray          # (3, 3) intrinsics, px
    depth_lag_s: float     # depth stamp - color stamp, s


def load_up_frames(bag: Path, times: list[float]) -> dict[float, UpFrame]:
    """Up color frames nearest to ``times`` (s since the first up color frame), with depth.

    Parameters
    ----------
    bag : Path
        Bag folder or ``.mcap`` file.
    times : list of float
        Frame times as in the frame file names (``..._up_t30.0.png`` -> 30.0).

    Returns
    -------
    dict[float, UpFrame]
        Keyed by the requested time.

    Notes
    -----
    Frame names use ``log_time - first log_time`` of the color topic, so frames are
    matched on that; depth is then matched on the header stamps.
    """
    color: list[tuple[float, int, np.ndarray]] = []     # (t, stamp ns, rgb)
    depth: list[tuple[int, np.ndarray]] = []
    k: np.ndarray | None = None
    t0: float | None = None
    want = np.array(times, float)
    for f in mcap_files(bag):
        with open(f, "rb") as fh:
            r = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, m, msg in r.iter_decoded_messages(topics=[UP_COLOR, UP_DEPTH, UP_INFO],
                                                          log_time_order=True):
                if ch.topic == UP_INFO:
                    k = np.array(msg.k, float).reshape(3, 3)
                elif ch.topic == UP_DEPTH:
                    depth.append((stamp_ns(msg, m.log_time), image_to_numpy(msg)))
                else:
                    t0 = m.log_time / 1e9 if t0 is None else t0
                    t = m.log_time / 1e9 - t0
                    if len(want) and np.abs(want - t).min() < 0.15:   # keep candidates only
                        color.append((t, stamp_ns(msg, m.log_time), image_to_numpy(msg)))
    if k is None or not depth:
        raise ValueError(f"{bag}: no up-camera depth or camera_info")
    d_ts = np.array([d[0] for d in depth])
    out: dict[float, UpFrame] = {}
    for want_t in times:
        t, st, rgb = min(color, key=lambda c: abs(c[0] - want_t))
        i = int(np.abs(d_ts - st).argmin())
        out[want_t] = UpFrame(t, rgb, depth[i][1], k, (d_ts[i] - st) / 1e9)
    return out


def to_points(z: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Depth (H, W) m -> ``(N, 3)`` points (m, optical frame) and the (H, W) bool mask used."""
    gy, gx = np.gradient(z)
    good = (z > 0.15) & (z < MAX_RANGE) & (np.hypot(gx, gy) < 0.05 * np.maximum(z, 0.5))
    v, u = np.nonzero(good)
    zz = z[good]
    return np.stack([(u - k[0, 2]) / k[0, 0] * zz, (v - k[1, 2]) / k[1, 1] * zz, zz], 1), good


def fit_floor(pts: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float, float] | None:
    """RANSAC floor plane: ``(up unit vector, camera height m, inlier fraction)`` or None.

    Notes
    -----
    Planes are kept if roughly horizontal (``n_y < -0.6``, ``|n_x| < 0.25``), 0.1-1.5 m
    below the camera, with < 5% of points more than 6 cm under them. The best (most
    points within 2 cm) is refined by least squares on its inliers.
    """
    if len(pts) < 100:
        return None
    p = pts[rng.choice(len(pts), min(8000, len(pts)), replace=False)]
    best: tuple[np.ndarray, float, float] | None = None
    for _ in range(1500):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-6:
            continue
        n /= np.linalg.norm(n)
        n = -n if n[1] > 0 else n                    # up is roughly -y
        cam_h = float(-n @ a)
        if n[1] > -0.6 or abs(n[0]) > 0.25 or not 0.1 < cam_h < 1.5:
            continue
        h = p @ n + cam_h
        inl = float((np.abs(h) < 0.02).mean())
        if (h < -0.06).mean() < 0.05 and (best is None or inl > best[2]):
            best = (n, cam_h, inl)
    if best is None:
        return None
    q = p[np.abs(p @ best[0] + best[1]) < 0.02]
    cen = q.mean(0)
    n = np.linalg.svd(q - cen, full_matrices=False)[2][-1]
    n = -n if n[1] > 0 else n
    return n, float(-n @ cen), best[2]


def up_floor(pts: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float, str]:
    """Floor for an up frame: ``(up unit vector, camera height m, "fit" | "nominal")``."""
    fl = fit_floor(pts[pts[:, 2] < 6], rng)    # near points: the floor fit is cleaner
    if fl is not None:
        n, h, inl = fl
        pitch = float(np.degrees(np.arcsin(-n[2])))
        if 0.55 <= h <= 0.85 and -20 <= pitch <= 5 and inl >= 0.08:
            return n, h, "fit"
    pitch, h = np.radians(NOMINAL_FLOOR[0]), NOMINAL_FLOOR[1]
    return np.array([0.0, -np.cos(pitch), -np.sin(pitch)]), h, "nominal"


def raster(x: np.ndarray, y: np.ndarray, order: np.ndarray, val: np.ndarray) -> np.ndarray:
    """Splat ``val`` (N, C) into a ``(ny, nx, C)`` grid (NaN = empty); highest ``order`` wins."""
    nx, ny = round((XLIM[1] - XLIM[0]) / CELL), round((YLIM[1] - YLIM[0]) / CELL)
    grid = np.full((ny, nx, val.shape[1]), np.nan)
    s = np.argsort(order)
    i = np.floor((x[s] - XLIM[0]) / CELL).astype(int)
    j = np.floor((y[s] - YLIM[0]) / CELL).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    grid[j[ok], i[ok]] = val[s][ok]
    return grid


def bev(frame: UpFrame, heat: list[np.ndarray], seed: int = 0
        ) -> tuple[np.ndarray, list[np.ndarray], str]:
    """Project a frame and heatmaps of the same size into the BEV.

    Parameters
    ----------
    frame : UpFrame
    heat : list of np.ndarray
        (H, W) maps in [0, 1] on the color pixels (e.g. prediction, target).
    seed : int
        RANSAC seed.

    Returns
    -------
    bev_rgb : np.ndarray
        (ny, nx, 3) float RGB in [0, 1], NaN where empty.
    bev_heat : list of np.ndarray
        (ny, nx) per map: hottest value per cell, NaN where empty or 0.
    floor : str
        ``"fit"`` or ``"nominal"``.
    """
    pts, good = to_points(frame.depth_mm / 1000.0, frame.k)
    n, cam_h, how = up_floor(pts, np.random.default_rng(seed))
    fwd = np.array([0, 0, 1.0]) - n[2] * n
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, n)
    h, x, y = pts @ n + cam_h, pts @ right, pts @ fwd
    keep = (h > -0.1) & (h < 2.0)
    rgb = frame.rgb[good][keep] / 255.0
    bev_rgb = raster(x[keep], y[keep], h[keep], rgb ** 0.6)
    out: list[np.ndarray] = []
    for m in heat:
        v = m[good][keep]
        hot = v > 0
        out.append(raster(x[keep][hot], y[keep][hot], v[hot], v[hot][:, None])[..., 0])
    return bev_rgb, out, how


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bag = REPO_ROOT / "data/bags/rosbag2_alpha_033_2026-11-22_04-59-27"
    t = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    fr = load_up_frames(bag, [t])[t]
    br, _, how = bev(fr, [])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].imshow(fr.rgb)
    ax[0].set_title(f"up t{fr.t:.1f}, depth lag {fr.depth_lag_s * 1e3:.0f} ms")
    ax[1].imshow(np.nan_to_num(br, nan=0.15), extent=(*XLIM, *YLIM), origin="lower")
    ax[1].set_title(f"BEV RGB (floor: {how})")
    out = REPO_ROOT / "data/plots/bev_up.png"
    fig.savefig(out, dpi=90)
    print(f"saved {out}")


def wrap_yaw(yaw: float) -> float:
    """Wrap an angle to (-pi, pi].

    Parameters
    ----------
    yaw : float
        Angle, rad; may be unwrapped (any multiple of 2 pi off), as odom yaw is.

    Returns
    -------
    float
        The same heading in (-pi, pi], rad.

    Notes
    -----
    ``atan2(sin(yaw), cos(yaw))``. Use it on differences too:
    ``wrap_yaw(a - b)`` is the signed turn from ``b`` to ``a`` (CCW positive).
    """
    return math.atan2(math.sin(yaw), math.cos(yaw))


def rot_matrix(theta_rad: float) -> npt.NDArray[np.float64]:
    """Transposed 2-D rotation matrix, for rotating row-vector points.

    Parameters
    ----------
    theta_rad : float
        Rotation angle, rad, CCW positive.

    Returns
    -------
    np.ndarray
        (2, 2) float64 ``[[cos, sin], [-sin, cos]]``.

    Notes
    -----
    This is ``R(theta).T``, where ``R = [[cos, -sin], [sin, cos]]`` is the usual CCW
    rotation of column vectors. For points stored as rows, ``points @ R(theta).T``
    rotates each point CCW by ``theta``, the same as ``(R(theta) @ points.T).T``.
    """
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    return np.array([
        [c, s],
        [-s, c]
    ])


def translate_2d(points: npt.NDArray[np.float64], pose_x: float, pose_y: float,
                 pose_yaw: float) -> npt.NDArray[np.float64]:
    """Rotate 2-D points CCW by ``pose_yaw``, then translate them by ``(pose_x, pose_y)``.

    Parameters
    ----------
    points : np.ndarray
        (N, 2) points as rows ``[x, y]``, in any length unit (m or cells).
    pose_x, pose_y : float
        Translation, same unit as ``points``.
    pose_yaw : float
        Rotation, rad, CCW positive; may be unwrapped.

    Returns
    -------
    np.ndarray
        (N, 2) float64 transformed points, same unit as ``points``.

    Notes
    -----
    ``p' = R(yaw) p + t`` per point, i.e. a frame -> parent transform: points in a
    frame whose pose in the parent is ``(pose_x, pose_y, pose_yaw)`` come out in the
    parent frame. Row-vector form: ``points @ rot_matrix(yaw) + t``.
    """
    R = rot_matrix(wrap_yaw(pose_yaw))
    T = np.array([pose_x, pose_y])
    return (points @ R) + T


def bev2costmap(
        bev_heat: npt.NDArray[np.float64],
        costmap: npt.NDArray[np.int8],
        cell_resolution: float,
        robot_pose: npt.NDArray[np.float64],
        origin: npt.NDArray[np.float64],
        heat_threshold: float = HEAT_THRESH,
        heat_placeholder: int = HEAT_PLACEHOLDER_VAL,
    ) -> npt.NDArray[np.int8]:
    """Mark the costmap cells under hot BEV cells with ``heat_placeholder``.

    Every BEV cell centre is moved camera frame -> base_footprint -> odom -> costmap
    cell; cells whose heat is >= ``heat_threshold`` and that land inside the costmap
    are marked.

    Parameters
    ----------
    bev_heat : np.ndarray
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
    heat_threshold : float, default :data:`HEAT_THRESH` (0.6)
        Minimum BEV heat, in [0, 1], for a cell to count as hot. NaN (empty) cells
        never count. The model's heat on seats is mostly 0.2-0.7.
    heat_placeholder : int, default :data:`HEAT_PLACEHOLDER_VAL` (-100)
        Value written into hot costmap cells. Must fit int8 (-128..127) and not clash
        with OccupancyGrid values (-1, 0..100).

    Returns
    -------
    np.ndarray
        ``costmap`` with hot cells set to ``heat_placeholder``.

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
    gives (-0.454, -0.031) m. Several BEV cells can land in one costmap cell; any hot
    one marks it.
    """
    # BEV cells -> camera-centred cells (x right, y forward)
    # NOTE: BEV cells are already cell resolution so anything in metres
    # needs to be converted
    bev_rows, bev_cols = np.indices(bev_heat.shape, dtype=np.int32).reshape(2, -1)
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

    # For future me: Even though the world coordinates are basically limitless, the 
    # origin continues to update with the pose, which bounds the costmap to a well
    # defined size and can only shift the x/y points by a few cells (usually)
    # The following transform handles that small transform correction and rotates
    # all the points by the heading (yaw) of the robot.
    # The result is a BEV heatmap where the points are aligned with the robot offset
    # from the origin, and rotated to match the heading of the bot
    pose = robot_pose
    trans_x, trans_y = (pose[:2] - origin) / res
    yaw = pose[2]
    x_c, y_c = translate_2d(np.vstack([x_b, y_b]).T, trans_x, trans_y, yaw).T

    # Floor them so we can index directly 
    x_c, y_c = np.floor(np.vstack([x_c, y_c])).astype(int)

    w_H, w_W = costmap.shape
    bounds_ok = (y_c >= 0) & (y_c < w_H) & (x_c >= 0) & (x_c < w_W)
    bev_flat = bev_heat.flatten()

    hot = np.isfinite(bev_flat) & (bev_flat >= heat_threshold) & bounds_ok
    costmap[y_c[hot], x_c[hot]] = heat_placeholder

    return costmap