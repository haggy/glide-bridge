"""Development samples: one up-camera RGB-D frame with its costmap, odometry and seats.

A sample is a folder (``data/nav/dev_samples/<n>/``) holding everything the navigation
code needs for one moment of a bag, so planner work doesn't need the bag or ROS:

- ``rgb.png``: (H, W, 3) uint8 RGB, ``/camera_up/color/image_raw_rfps``.
- ``depth.png``: (H, W) uint16 mm, 0 = no reading, ``/camera_up/depth/image_raw_rfps``
  (registered to color in data-collection mode, so pixels line up with ``rgb.png``).
- ``camera.json``: intrinsics ``K`` (3x3), distortion ``D``, size, frame ids.
- ``costmap.npz``: the costmap at the frame (see Notes).
- ``odom.json``: ``/odom`` pose interpolated to the frame (x, y, yaw) and the nearest raw
  message (pose quaternion and twist; ``twist.linear.x`` reads ~3.4x too fast).
- ``tf.json``: every ``/tf_static`` transform and the last ``/tf`` transform of each
  (parent, child) pair at or before the frame.
- ``seats.json`` + ``masks/seat_<k>.png``: the frame's auto-labelled seats that passed
  the training filters (:func:`src.model.dataset.usable_labels`), with their scores,
  median depth and how much of each falls on obstacle cells of the costmap.
- ``heat.npy``: (H, W) float32 heatmap predicted by the AffordGlide checkpoint in
  ``meta.json``.
- ``meta.json``: bag, stamps, time offsets between the streams, selection stats.
- ``preview.png``: image + seats, depth, heatmap, synthetic and recorded costmaps.

Examples
--------
Rank candidate frames, then save one::

    PYTHONPATH=. uv run python -m src.nav.dev_sample --search
    PYTHONPATH=. uv run python -m src.nav.dev_sample --save \\
        rosbag2_alpha_033_2026-11-25_23-26-22 up_t57.3 data/nav/dev_samples/1

Load one in code::

    from src.nav.dev_sample import load
    s = load(Path("data/nav/dev_samples/1"))
    s.occupancy, s.origin, s.pose, s.rgb, s.depth_m, s.seats

Notes
-----
The costmaps recorded on 2026-11-25 (``/local_costmap/costmap``) have no obstacle
cells and are >= 93% unknown (the traversability layer received no points), so the
working costmap is the synthetic one from :mod:`src.nav.synthetic_costmap`, built from
the same bag's depth and odom; its update triggered by this very depth frame is used.
``costmap.npz`` holds:

- ``occupancy``: (n, n) int8 ``OccupancyGrid`` values, as the Glide publishes them on
  ``/local_costmap/costmap``: -1 unknown, 0 free, 1-98 inflation, 99 inscribed,
  100 lethal. Use this one.
- ``nav2_cost``: the same map in Nav2's internal encoding (uint8: 0 free ... 253
  inscribed, 254 lethal, 255 unknown); only for comparing with Nav2 internals.
- ``origin``: (2,) odom m of the corner of cell [0, 0]; ``resolution`` m. Row = y,
  column = x: cell (r, c) has its centre at ``origin + (c + 0.5, r + 0.5) * resolution``.
- ``rec_occupancy``, ``rec_origin``, ``rec_stamp_ns``: the recorded costmap nearest the
  frame, for reference (``map`` frame; ``map -> odom`` is identity in these bags).
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from PIL import Image

from glide_bridge.mcap_utils import image_to_numpy, mcap_files, stamp_ns
from src.model.bev import to_points
from src.model.dataset import SOURCES, FrameLabel, LabelSource, combined_score, usable_labels
from src.nav.synthetic_costmap import (CAMERAS, INSCRIBED, LETHAL, MAX_POINT_H, OBST_MAX_RANGE,
                                       OBST_MIN_H, RES, UNKNOWN, floor_for, ground_coords,
                                       to_occupancy)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
BAGS_DIR: Path = REPO_ROOT / "data/bags"
SYNTH_DIR: Path = REPO_ROOT / "data/synthetic"
CHECKPOINT: Path = REPO_ROOT / "data/runs/2026-11-28_with_1125/best.pt"
COLOR: str = "/camera_up/color/image_raw_rfps"
DEPTH: str = "/camera_up/depth/image_raw_rfps"
INFO: str = "/camera_up/color/camera_info"
COSTMAP: str = "/local_costmap/costmap"
UP = CAMERAS[0]
# Search: bags whose synthetic costmap uses proper floor fits. 22-59-16 is a short
# stationary clip with the handle tilted (camera ~26 deg down), outside the fit limits.
SEARCH_BAGS: tuple[str, ...] = ("rosbag2_alpha_033_2026-11-25_23-26-22",
                                "rosbag2_alpha_033_2026-11-25_23-29-23")
LETHAL_RANGE: tuple[float, float] = (0.05, 0.35)   # share of the window: "a good mix"
MIN_FREE: float = 0.25


def label_source(bag: str) -> LabelSource:
    """The :data:`SOURCES` entry whose frames come from ``bag``'s date (here 11-25)."""
    for src in SOURCES:
        if any(src.frames_dir.glob(f"{bag}_up_t*.png")):
            return src
    raise ValueError(f"no labelled frames for {bag}")


def color_index(bag: Path) -> dict[str, tuple[int, int]]:
    """Frame key (``up_t57.3``) -> ``(log time ns, header stamp ns)`` of the color message.

    Notes
    -----
    Frame names use ``t = (log - first log) / 1e9`` rounded to 0.1 s
    (``extract_frames.py``). Frames logged < 0.1 s apart share a name; the last one was
    written to disk, so the last one wins here too. The header stamp is read straight
    from the CDR bytes (``sec`` int32 and ``nanosec`` uint32 after the 4-byte
    encapsulation header), without decoding the image.
    """
    out: dict[str, tuple[int, int]] = {}
    first: int | None = None
    for f in mcap_files(bag):
        with open(f, "rb") as fh:
            for _, _, m in make_reader(fh).iter_messages(topics=[COLOR], log_time_order=True):
                first = m.log_time if first is None else first
                sec, nsec = struct.unpack_from("<iI", m.data, 4)
                out[f"up_t{(m.log_time - first) / 1e9:.1f}"] = (m.log_time,
                                                                 sec * 1_000_000_000 + nsec)
    return {k.replace("t-0.0", "t0.0"): v for k, v in out.items()}


def window_stats(cost: np.ndarray) -> dict[str, float]:
    """Shares of the costmap window that are unknown, free, lethal (254) and inscribed (253)."""
    return {"unknown": float((cost == UNKNOWN).mean()), "free": float((cost == 0).mean()),
            "lethal": float((cost == LETHAL).mean()),
            "inscribed": float((cost == INSCRIBED).mean())}


def seat_in_costmap(depth_m: np.ndarray, k: np.ndarray, mask: np.ndarray, pose: np.ndarray,
                    origin: np.ndarray, cost: np.ndarray, seed: int = 0
                    ) -> tuple[float, float, int]:
    """Where a seat's pixels land in the costmap.

    Parameters
    ----------
    depth_m : np.ndarray
        (H, W) float depth, m (0 = none).
    k : np.ndarray
        (3, 3) intrinsics.
    mask : np.ndarray
        (H, W) bool seat mask.
    pose : np.ndarray
        Robot odom ``(x, y, yaw)``.
    origin : np.ndarray
        Costmap origin, odom m.
    cost : np.ndarray
        (n, n) uint8 Nav2 costs.

    Returns
    -------
    on_obstacle : float
        Share of the seat's markable points (``OBST_MIN_H < h < MAX_POINT_H`` above the
        floor, range <= ``OBST_MAX_RANGE``) on cells >= ``INSCRIBED``; NaN if none.
    median_range : float
        Median horizontal distance of the seat's points from the camera, m.
    n_points : int
        Markable points inside the window.

    Notes
    -----
    Same geometry as the synthetic costmap: floor plane fitted on this frame, camera at
    ``UP.xy_in_base`` in ``base_footprint``, then rotated by the odom yaw.
    """
    pts, good = to_points(depth_m, k)
    n, cam_h, _ = floor_for(UP, pts, np.random.default_rng(seed), None)
    seat = pts[mask[good]]
    if len(seat) == 0:
        return float("nan"), float("nan"), 0
    f, l, h = ground_coords(seat, n, cam_h)
    rng_m = np.hypot(f, l)
    keep = (h > OBST_MIN_H) & (h < MAX_POINT_H) & (rng_m <= OBST_MAX_RANGE)
    bx, by = f[keep] + UP.xy_in_base[0], l[keep] + UP.xy_in_base[1]
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    col = ((x + c * bx - s * by - origin[0]) / RES).astype(int)
    row = ((y + s * bx + c * by - origin[1]) / RES).astype(int)
    inside = (col >= 0) & (col < cost.shape[1]) & (row >= 0) & (row < cost.shape[0])
    if not inside.any():
        return float("nan"), float(np.median(rng_m)), 0
    hit = cost[row[inside], col[inside]] >= INSCRIBED
    return float(hit.mean()), float(np.median(rng_m)), int(inside.sum())


def search(bags: tuple[str, ...] = SEARCH_BAGS, top: int = 12) -> list[dict[str, Any]]:
    """Rank labelled up frames as development samples.

    Returns
    -------
    list of dict
        Best first. A frame qualifies if it has seats passing the training filters, its
        synthetic costmap (the update from this depth frame) has a lethal share in
        :data:`LETHAL_RANGE` and a free share >= :data:`MIN_FREE`. Ranked by unknown
        share (lower is better), then by seats seen in the costmap.

    Notes
    -----
    Seats count as "in the costmap" when >= 30% of their markable points sit on
    inscribed/lethal cells; that check needs the depth frame, so it runs on the 3 * top
    best frames by unknown share only.
    """
    rows: list[dict[str, Any]] = []
    indexes: dict[str, dict[str, tuple[int, int]]] = {}
    for name in bags:
        bag = BAGS_DIR / name
        src = label_source(name)
        labels, _ = usable_labels(src, camera="up")
        labels = [lab for lab in labels if lab.recording == name and lab.seats]
        idx = indexes[name] = color_index(bag)
        d = np.load(SYNTH_DIR / name / "costmaps.npz")
        up = np.flatnonzero(d["camera"] == "up")
        for lab in labels:
            if lab.key not in idx:
                continue
            _, stamp = idx[lab.key]
            i = int(up[np.abs(d["stamp_ns"][up] - stamp).argmin()])
            dt = abs(int(d["stamp_ns"][i]) - stamp) / 1e6
            st = window_stats(d["cost"][i])
            if dt > 50 or not LETHAL_RANGE[0] <= st["lethal"] <= LETHAL_RANGE[1] \
                    or st["free"] < MIN_FREE:
                continue
            rows.append({"bag": name, "key": lab.key, "label": lab, "cm_index": i,
                         "dt_ms": dt, **st, "seats": len(lab.seats),
                         "ignored": len(lab.ignored)})
    rows.sort(key=lambda r: r["unknown"])
    for r in rows[: 3 * top]:
        log_t, stamp = indexes[r["bag"]][r["key"]]
        depth, k, _ = depth_at(BAGS_DIR / r["bag"], stamp, log_t)
        d = np.load(SYNTH_DIR / r["bag"] / "costmaps.npz")
        i = r["cm_index"]
        seen = 0
        for s in r["label"].seats:
            m = seat_mask(r["label"], s.index)
            on, _, n = seat_in_costmap(depth, k, m, d["pose"][i], d["origin"][i], d["cost"][i])
            seen += int(n > 0 and on >= 0.3)
        r["seats_in_costmap"] = seen
    best = [r for r in rows[: 3 * top] if r["seats_in_costmap"] > 0]
    best.sort(key=lambda r: (r["unknown"] - 0.02 * r["seats_in_costmap"]))
    return best[:top]


def seat_mask(label: FrameLabel, index: int) -> np.ndarray:
    """(H, W) bool mask of seat ``index`` of ``label``."""
    assert label.source is not None
    stem = Path(label.image).stem
    return np.array(Image.open(label.source.labels_dir / "masks" / f"{stem}_{index}.png")) > 127


def depth_at(bag: Path, stamp: int, log_t: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Up depth frame nearest ``stamp`` (header ns): ``(depth m, K, its stamp ns)``.

    Only messages logged within 1 s of ``log_t`` (the color frame's log time) are read.
    """
    best: tuple[int, Any] | None = None
    k: np.ndarray | None = None
    for f in mcap_files(bag):
        with open(f, "rb") as fh:
            r = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, m, msg in r.iter_decoded_messages(
                    topics=[DEPTH, INFO], start_time=log_t - 1_000_000_000,
                    ending_before=log_t + 1_000_000_000):
                if ch.topic == INFO:
                    k = np.array(msg.k, float).reshape(3, 3)
                    continue
                t = stamp_ns(msg, m.log_time)
                if best is None or abs(t - stamp) < abs(best[0] - stamp):
                    best = (t, msg)
    assert best is not None and k is not None
    return image_to_numpy(best[1]).astype(np.float64) / 1000.0, k, best[0]


def tf_to_dict(t: Any) -> dict[str, Any]:
    """A ``geometry_msgs/TransformStamped`` as plain numbers."""
    tr, q = t.transform.translation, t.transform.rotation
    return {"parent": t.header.frame_id, "child": t.child_frame_id,
            "stamp_ns": t.header.stamp.sec * 1_000_000_000 + t.header.stamp.nanosec,
            "translation": [tr.x, tr.y, tr.z], "rotation_xyzw": [q.x, q.y, q.z, q.w]}


def save(bag_name: str, key: str, out: Path, checkpoint: Path = CHECKPOINT) -> Path:
    """Write the sample for frame ``key`` (``up_t57.3``) of ``bag_name`` to ``out``.

    Returns
    -------
    Path
        ``out``.

    Raises
    ------
    ValueError
        If the frame has no usable labels or no synthetic costmap.
    """
    from src.model.infer import HeatmapPredictor   # torch only when saving

    bag = BAGS_DIR / bag_name
    src = label_source(bag_name)
    labels, _ = usable_labels(src, camera="up")
    lab = next((x for x in labels if x.recording == bag_name and x.key == key), None)
    if lab is None:
        raise ValueError(f"{bag_name} {key}: not among the usable labelled frames")
    log_t, stamp = color_index(bag)[key]
    win = (log_t - 2_000_000_000, log_t + 2_000_000_000)   # log-time window to read

    rgb: np.ndarray | None = None
    info: Any = None
    depth_msg: tuple[int, Any] | None = None
    rec: tuple[int, Any] | None = None
    odom: list[tuple[int, Any]] = []
    tf_static: dict[tuple[str, str], dict[str, Any]] = {}
    tf_dyn: dict[tuple[str, str], dict[str, Any]] = {}
    for f in mcap_files(bag):
        with open(f, "rb") as fh:
            r = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, m, msg in r.iter_decoded_messages(topics=["/tf_static"]):
                for t in msg.transforms:
                    tf_static[(t.header.frame_id, t.child_frame_id)] = tf_to_dict(t)
            for _, ch, m, msg in r.iter_decoded_messages(
                    topics=[COLOR, DEPTH, INFO, COSTMAP, "/odom", "/tf"],
                    start_time=win[0], ending_before=win[1], log_time_order=True):
                t = stamp_ns(msg, m.log_time)
                if ch.topic == COLOR and m.log_time == log_t:
                    rgb = image_to_numpy(msg)
                elif ch.topic == INFO:
                    info = msg
                elif ch.topic == DEPTH and (depth_msg is None
                                            or abs(t - stamp) < abs(depth_msg[0] - stamp)):
                    depth_msg = (t, msg)
                elif ch.topic == COSTMAP and (rec is None or abs(t - stamp) < abs(rec[0] - stamp)):
                    rec = (t, msg)
                elif ch.topic == "/odom":
                    odom.append((t, msg))
                elif ch.topic == "/tf" and m.log_time <= log_t:
                    for tt in msg.transforms:
                        tf_dyn[(tt.header.frame_id, tt.child_frame_id)] = tf_to_dict(tt)
    if rgb is None or depth_msg is None or info is None or not odom:
        raise ValueError(f"{bag_name} {key}: missing color, depth, camera_info or odom")

    d = np.load(SYNTH_DIR / bag_name / "costmaps.npz")
    up = np.flatnonzero(d["camera"] == "up")
    i = int(up[np.abs(d["stamp_ns"][up] - stamp).argmin()])
    cost: np.ndarray = d["cost"][i]
    depth_mm: np.ndarray = image_to_numpy(depth_msg[1])                 # (H, W) uint16 mm
    k = np.array(info.k, float).reshape(3, 3)

    out.mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    Image.fromarray(rgb).save(out / "rgb.png")
    Image.fromarray(depth_mm.astype(np.uint16)).save(out / "depth.png")
    (out / "camera.json").write_text(json.dumps({
        "K": k.tolist(), "D": list(info.d), "distortion_model": info.distortion_model,
        "width": info.width, "height": info.height,
        "color_frame_id": info.header.frame_id,
        "depth_frame_id": depth_msg[1].header.frame_id,
        "note": "depth is registered to color (data-collection mode): same pixels, same K"},
        indent=2))

    rec_occ: np.ndarray = np.array(rec[1].data, np.int8).reshape(rec[1].info.height,
                                                                rec[1].info.width) if rec \
        else np.zeros((0, 0), np.int8)
    np.savez_compressed(
        out / "costmap.npz", occupancy=to_occupancy(cost), nav2_cost=cost, origin=d["origin"][i],
        resolution=np.float64(RES), stamp_ns=np.int64(d["stamp_ns"][i]),
        rec_occupancy=rec_occ,
        rec_origin=np.array([rec[1].info.origin.position.x, rec[1].info.origin.position.y])
        if rec else np.zeros(2), rec_stamp_ns=np.int64(rec[0] if rec else 0))

    ts = np.array([t for t, _ in odom], np.int64)
    xs = np.array([[mm.pose.pose.position.x, mm.pose.pose.position.y] for _, mm in odom])
    qs = [mm.pose.pose.orientation for _, mm in odom]
    yaw = np.unwrap([np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
                     for q in qs])
    j = int(np.abs(ts - stamp).argmin())
    near = odom[j][1]
    pose = [float(np.interp(stamp, ts, xs[:, 0])), float(np.interp(stamp, ts, xs[:, 1])),
            float(np.interp(stamp, ts, yaw))]
    pp, tw = near.pose.pose, near.twist.twist
    (out / "odom.json").write_text(json.dumps({
        "frame_id": near.header.frame_id, "child_frame_id": near.child_frame_id,
        "pose_xy_yaw": pose, "note_pose": "interpolated to the color stamp",
        "nearest": {"stamp_ns": int(ts[j]),
                    "position": [pp.position.x, pp.position.y, pp.position.z],
                    "orientation_xyzw": [pp.orientation.x, pp.orientation.y,
                                         pp.orientation.z, pp.orientation.w],
                    "twist_linear": [tw.linear.x, tw.linear.y, tw.linear.z],
                    "twist_angular": [tw.angular.x, tw.angular.y, tw.angular.z]},
        "note_twist": "twist.linear.x reads ~3.4x too fast; use the pose for speed",
        "speed_from_pose_mps": float(np.hypot(*np.gradient(xs, ts / 1e9, axis=0)[j]))},
        indent=2))
    (out / "tf.json").write_text(json.dumps({"tf_static": list(tf_static.values()),
                                             "tf_latest_before_frame": list(tf_dyn.values())},
                                            indent=2))

    depth_m = depth_mm.astype(np.float64) / 1000.0
    seats = []
    for k_out, s in enumerate(lab.seats):
        m = seat_mask(lab, s.index)
        Image.fromarray(m.astype(np.uint8) * 255).save(out / "masks" / f"seat_{k_out}.png")
        on, rng_m, n = seat_in_costmap(depth_m, k, m, np.array(pose), d["origin"][i], cost)
        z = depth_m[m & (depth_m > 0)]
        seats.append({"index": k_out, "label": s.label, "box_xyxy_px": s.box,
                      "point_xy_px": s.point, "mask": f"masks/seat_{k_out}.png",
                      "mask_area_px": int(m.sum()), "p_sit": lab.p_sit,
                      "yolo_conf": s.yolo_conf, "yolo_label": s.yolo_label,
                      "combined_score": combined_score(lab, s),
                      "median_depth_m": float(np.median(z)) if len(z) else None,
                      "median_range_m": rng_m, "costmap_points": n,
                      "share_on_obstacle_cells": on})
    (out / "seats.json").write_text(json.dumps({
        "source": str(lab.source.labels_dir if lab.source else ""), "image": lab.image,
        "seats": seats,
        "ignored_boxes": [{"label": s.label, "box_xyxy_px": s.box} for s in lab.ignored]},
        indent=2))

    heat = HeatmapPredictor(checkpoint)(rgb)
    np.save(out / "heat.npy", heat.astype(np.float32))

    stats = window_stats(cost)
    meta = {
        "bag": bag_name, "frame": key, "image_file": lab.image,
        "color_stamp_ns": stamp, "color_log_time_ns": log_t,
        "offsets_ms": {"depth": (depth_msg[0] - stamp) / 1e6,
                       "synthetic_costmap": (int(d["stamp_ns"][i]) - stamp) / 1e6,
                       "recorded_costmap": (rec[0] - stamp) / 1e6 if rec else None,
                       "odom_nearest": (int(ts[j]) - stamp) / 1e6},
        "synthetic_costmap": {"file": str((SYNTH_DIR / bag_name).relative_to(REPO_ROOT)),
                              "index": i, "floor": str(d["floor"][i]),
                              "cam_h_m": float(d["cam_h"][i]), **stats},
        "recorded_costmap": {"unknown": float((rec_occ == -1).mean()) if rec_occ.size else None,
                             "max": int(rec_occ.max()) if rec_occ.size else None},
        "checkpoint": str(checkpoint.relative_to(REPO_ROOT)),
        "frames": {"costmap": "odom (synthetic); recorded costmap in map = odom",
                   "image": "optical: x right, y down, z forward",
                   "robot": "base_footprint, x forward, y left"},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    preview(out)
    return out


@dataclass
class DevSample:
    """A loaded development sample (see the module docstring for units and frames)."""

    rgb: np.ndarray          # (H, W, 3) uint8 RGB
    depth_m: np.ndarray      # (H, W) float64 m, 0 = no reading
    k: np.ndarray            # (3, 3) intrinsics
    occupancy: np.ndarray    # (n, n) int8 OccupancyGrid values (-1, 0-100), as on the Glide
    nav2_cost: np.ndarray    # (n, n) uint8 Nav2 internal costs (same map; 253/254/255)
    origin: np.ndarray       # (2,) odom m, corner of cell [0, 0]
    resolution: float        # m per cell
    pose: np.ndarray         # (3,) robot odom (x m, y m, yaw rad)
    seats: list[dict[str, Any]]
    masks: list[np.ndarray]  # (H, W) bool, one per seat
    heat: np.ndarray         # (H, W) float32 predicted heatmap
    rec_occupancy: np.ndarray   # recorded costmap (reference only)
    rec_origin: np.ndarray
    tf: dict[str, Any]
    meta: dict[str, Any]


def load(path: Path) -> DevSample:
    """Read a sample folder written by :func:`save`."""
    cm = np.load(path / "costmap.npz")
    cam = json.loads((path / "camera.json").read_text())
    seats = json.loads((path / "seats.json").read_text())["seats"]
    return DevSample(
        rgb=np.array(Image.open(path / "rgb.png").convert("RGB")),
        depth_m=np.array(Image.open(path / "depth.png"), np.float64) / 1000.0,
        k=np.array(cam["K"]), occupancy=cm["occupancy"], nav2_cost=cm["nav2_cost"],
        origin=cm["origin"], resolution=float(cm["resolution"]),
        pose=np.array(json.loads((path / "odom.json").read_text())["pose_xy_yaw"]),
        seats=seats,
        masks=[np.array(Image.open(path / s["mask"])) > 127 for s in seats],
        heat=np.load(path / "heat.npy"), rec_occupancy=cm["rec_occupancy"],
        rec_origin=cm["rec_origin"], tf=json.loads((path / "tf.json").read_text()),
        meta=json.loads((path / "meta.json").read_text()))


def preview(path: Path) -> Path:
    """Save ``preview.png``: image + seat masks, depth, heatmap, both costmaps."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from demos.synthetic_costmap_demo import cost_rgb

    s = load(path)
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    img = s.rgb.astype(np.float32) / 255
    for m in s.masks:
        img[m] = 0.55 * img[m] + 0.45 * np.array([0.0, 1.0, 1.0])
    ax[0, 0].imshow(img)
    for seat in s.seats:
        x1, y1, x2, y2 = seat["box_xyxy_px"]
        ax[0, 0].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime"))
        ax[0, 0].text(x1, y1 - 3, f"{seat['index']} {seat['label']} "
                      f"{seat['median_depth_m'] or float('nan'):.1f} m", color="lime", fontsize=7)
    ax[0, 0].set_title(f"{s.meta['bag'][18:]} {s.meta['frame']}: {len(s.seats)} seats")
    dm = np.where(s.depth_m > 0, s.depth_m, np.nan)
    im = ax[0, 1].imshow(dm, cmap="viridis", vmin=0, vmax=6)
    fig.colorbar(im, ax=ax[0, 1], fraction=0.03, label="m")
    ax[0, 1].set_title("depth (registered to color)")
    ax[0, 2].imshow(s.rgb)
    ax[0, 2].imshow(s.heat, cmap="inferno", alpha=0.6, vmin=0, vmax=1)
    ax[0, 2].set_title(f"predicted heat ({Path(s.meta['checkpoint']).parent.name})")
    for a in ax[0]:
        a.axis("off")

    def draw(a: Any, cost: np.ndarray, origin: np.ndarray, title: str) -> None:
        n = cost.shape[0]
        ext = (origin[0], origin[0] + n * s.resolution, origin[1], origin[1] + n * s.resolution)
        a.imshow(cost_rgb(cost), origin="lower", extent=ext, interpolation="nearest")
        x, y, yaw = s.pose
        a.arrow(x, y, 0.6 * np.cos(yaw), 0.6 * np.sin(yaw), color="cyan", width=0.04,
                length_includes_head=True)
        a.set(xlim=ext[:2], ylim=ext[2:], aspect="equal", title=title, xlabel="odom x (m)",
              ylabel="odom y (m)")

    st = s.meta["synthetic_costmap"]
    draw(ax[1, 0], s.nav2_cost, s.origin, f"synthetic costmap: unknown {st['unknown']:.0%}, "
         f"free {st['free']:.0%}, lethal {st['lethal']:.0%}")
    # recorded OccupancyGrid -> Nav2 cost colours for the same plot style
    rec = s.rec_occupancy.astype(np.int16)
    rec_cost = np.where(rec < 0, UNKNOWN, np.where(rec >= 100, LETHAL,
                        np.where(rec >= 99, INSCRIBED, (rec * 252 / 98)))).astype(np.uint8)
    draw(ax[1, 1], rec_cost, s.rec_origin, f"recorded /local_costmap/costmap: "
         f"unknown {s.meta['recorded_costmap']['unknown']:.0%}")
    # seats projected into the synthetic costmap
    a = ax[1, 2]
    draw(a, s.nav2_cost, s.origin, "seats on the synthetic costmap")
    pts, good = to_points(s.depth_m, s.k)
    n, cam_h, _ = floor_for(UP, pts, np.random.default_rng(0), None)
    for seat, m in zip(s.seats, s.masks):
        f, l, h = ground_coords(pts[m[good]], n, cam_h)
        keep = (h > OBST_MIN_H) & (h < MAX_POINT_H)
        bx, by = f[keep] + UP.xy_in_base[0], l[keep] + UP.xy_in_base[1]
        x, y, yaw = s.pose
        c, si = np.cos(yaw), np.sin(yaw)
        a.scatter(x + c * bx - si * by, y + si * bx + c * by, s=1, alpha=0.4,
                  label=f"seat {seat['index']}")
    a.legend(fontsize=7, markerscale=8, loc="upper right")
    fig.suptitle("gray unknown, white free, orange inscribed, black lethal, cyan robot "
                 "(base_footprint) and heading", fontsize=9)
    fig.tight_layout()
    p = path / "preview.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    return p


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--search", action="store_true", help="rank candidate frames")
    g.add_argument("--save", nargs=3, metavar=("BAG", "FRAME", "OUT"),
                   help="save frame (e.g. up_t57.3) of BAG to OUT")
    p.add_argument("--top", type=int, default=12)
    args = p.parse_args()
    if args.search:
        for r in search(top=args.top):
            print(f"{r['bag'][18:]} {r['key']:10s} unknown {r['unknown']:.2f} free "
                  f"{r['free']:.2f} lethal {r['lethal']:.2f} seats {r['seats']} "
                  f"(in costmap {r['seats_in_costmap']}, ignored boxes {r['ignored']}) "
                  f"dt {r['dt_ms']:.0f} ms")
        return 0
    bag, key, out = args.save
    print(f"saved {save(bag, key, Path(out))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
