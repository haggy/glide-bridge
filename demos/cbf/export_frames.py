#!/usr/bin/env python3
"""Export planner inputs from bags: the small, fixed dataset the paper's figures are made from.

For every ``--every``-th up color frame of a bag (in time order, so the output does not
depend on replay timing), this runs the perception half of the pipeline once and saves
what the planner needs:

    up color -> heatmap (affordance model) -> BEV (up depth) -> bev2costmap on the
    synthetic costmap nearest the depth stamp, robot at the odom pose at that stamp

``demos/cbf/main_results.py`` then plans on these frames with numpy, matplotlib and
OpenCV only (no ROS, torch or bags), which is what goes into the code ZIP.

Run (uv env with the ``model`` group, from the repo root)::

    uv run python demos/cbf/export_frames.py                       # the default bag set
    uv run python demos/cbf/export_frames.py data/bags/rosbag2_alpha_033_2026-11-25_23-29-23
    uv run python demos/cbf/export_frames.py BAG --every 1 --ckpt data/runs/<run>/best.pt

The default checkpoint is the one ``demos/README.md`` names as the best affordance model.

Output, per bag, ``data/cbf_frames/<bag>/``:

- ``frames.npz``: ``t`` (N,) s since the bag's first up color frame; ``stamp_ns`` (N,)
  color header stamps; ``occupancy`` (N, H, W) int8 costmap after ``bev2costmap`` (seat
  cells = -100); ``origin`` (N, 2) m; ``pose`` (N, 3) x, y (m), yaw (rad) in odom at the
  depth stamp; ``speed`` (N,) walking speed from odom displacement over +-0.25 s, m/s;
  ``depth_lag`` (N,) depth - color stamp, s; ``resolution`` () m.
- ``overlay/NNNN.jpg``: the color frame with the heatmap, 320x180, for the figures.
- ``meta.json``: bag, checkpoint (name + sha256 prefix), every, thresholds, costmap
  source, date.

Notes
-----
Needs ``data/synthetic/<bag>/costmaps.npz`` (``python -m src.nav.synthetic_costmap``):
the recorded costmaps are mostly unknown (RB-9). Costmap and pose are taken at the depth
frame's stamp, as in the live viewer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from glide_bridge.mcap_utils import image_to_numpy, mcap_files, stamp_ns  # noqa: E402
from src.model.bev import (CELL, HEAT_PLACEHOLDER_VAL, HEAT_THRESH, UP_COLOR, UP_DEPTH,  # noqa: E402
                           UP_INFO, UpFrame, bev, bev2costmap)
from src.nav.synthetic_costmap import to_occupancy  # noqa: E402
from src.planner_cbf import goals as planner_goals  # noqa: E402

OUT_ROOT: Path = REPO_ROOT / "data/cbf_frames"
SYNTH_ROOT: Path = REPO_ROOT / "data/synthetic"
# The paper's bag set: nav-mode bags with synthetic costmaps and seats in view.
DEFAULT_BAGS: tuple[str, ...] = ("rosbag2_alpha_033_2026-11-25_23-29-23",   # classroom
                                 "rosbag2_alpha_033_2026-11-25_23-26-22",   # hallways, atrium, cafe
                                 "rosbag2_alpha_033_2026-11-21_08-29-39",   # lounge / cafe
                                 "rosbag2_alpha_033_2026-11-22_04-59-27")   # atrium lounge
OVERLAY_SIZE: tuple[int, int] = (320, 180)     # (W, H) px


def read_bag(bag: Path) -> tuple[list[tuple[int, int, np.ndarray]], list[tuple[int, np.ndarray]],
                                  np.ndarray, npt.NDArray[np.float64]]:
    """One pass over a bag.

    Returns
    -------
    color : list of (log ns, stamp ns, (H, W, 3) uint8 RGB)
    depth : list of (stamp ns, (H, W) uint16 mm)
    k : np.ndarray
        (3, 3) up color intrinsics, px.
    odom : np.ndarray
        (M, 3) stamp ns, x m, y m, sorted by stamp.
    """
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    color: list[tuple[int, int, np.ndarray]] = []
    depth: list[tuple[int, np.ndarray]] = []
    odom: list[tuple[int, float, float]] = []
    k: np.ndarray | None = None
    for f in mcap_files(bag):
        with open(f, "rb") as fh:
            r = make_reader(fh, decoder_factories=[DecoderFactory()])
            for _, ch, m, msg in r.iter_decoded_messages(
                    topics=[UP_COLOR, UP_DEPTH, UP_INFO, "/odom"], log_time_order=True):
                if ch.topic == UP_INFO:
                    k = np.array(msg.k, float).reshape(3, 3)
                elif ch.topic == UP_DEPTH:
                    depth.append((stamp_ns(msg, m.log_time), image_to_numpy(msg)))
                elif ch.topic == UP_COLOR:
                    color.append((m.log_time, stamp_ns(msg, m.log_time), image_to_numpy(msg)))
                else:
                    p = msg.pose.pose.position
                    odom.append((stamp_ns(msg, m.log_time), p.x, p.y))
    if k is None or not depth or not color or not odom:
        raise ValueError(f"{bag}: needs up color, depth, camera_info and /odom")
    od = np.array(odom, np.float64)
    return color, depth, k, od[np.argsort(od[:, 0])]


def speed_at(odom: npt.NDArray[np.float64], t_ns: int, half_window_s: float = 0.25) -> float:
    """Walking speed, m/s: odom displacement over ``t +- half_window_s`` / elapsed time.

    Notes
    -----
    ``v = |p(t + w) - p(t - w)| / (2 w)``, positions interpolated in time. The bags'
    ``twist.linear.x`` is unusable (median ~2.7 m/s on 11-25 23-29 vs ~0.7 m/s from
    the pose).
    """
    w = half_window_s * 1e9
    ta, tb = max(t_ns - w, odom[0, 0]), min(t_ns + w, odom[-1, 0])
    if tb - ta < 0.1e9:
        return float("nan")
    pa = [np.interp(ta, odom[:, 0], odom[:, i]) for i in (1, 2)]
    pb = [np.interp(tb, odom[:, 0], odom[:, i]) for i in (1, 2)]
    return float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]) / ((tb - ta) / 1e9))


def export(bag: Path, ckpt: Path, every: int, out_root: Path = OUT_ROOT) -> Path:
    """Export one bag (see the module docstring); returns the output folder."""
    from src.model.infer import HeatmapPredictor, overlay
    name = bag.name if bag.is_dir() else bag.parent.name
    synth = SYNTH_ROOT / name / "costmaps.npz"
    if not synth.exists():
        raise FileNotFoundError(f"{synth} missing: python -m src.nav.synthetic_costmap {bag}")
    cm = np.load(synth)
    cm_ns: npt.NDArray[np.int64] = cm["stamp_ns"]
    res = float(json.loads((synth.parent / "meta.json").read_text())["params"]["resolution"])
    if abs(res - CELL) > 1e-9:
        raise ValueError(f"costmap resolution {res} != BEV cell {CELL}")

    t0 = time.perf_counter()
    color, depth, k, odom = read_bag(bag)
    d_ns = np.array([d[0] for d in depth])
    predict = HeatmapPredictor(ckpt)
    out = out_root / name
    (out / "overlay").mkdir(parents=True, exist_ok=True)
    for old in (out / "overlay").glob("*.jpg"):
        old.unlink()
    rows: dict[str, list] = {key: [] for key in ("t", "stamp_ns", "occupancy", "origin", "pose",
                                                  "speed", "depth_lag")}
    log0 = color[0][0]
    for i, (log_ns, st, rgb) in enumerate(color[::every]):
        j = int(np.abs(d_ns - st).argmin())
        dst, dimg = depth[j]
        if dimg.shape != rgb.shape[:2]:
            continue
        c = int(np.abs(cm_ns - dst).argmin())
        occ: npt.NDArray[np.int8] = to_occupancy(cm["cost"][c])
        origin: npt.NDArray[np.float64] = cm["origin"][c]
        # Pose at the depth stamp from the costmap builder's own odom (same interpolation).
        pose: npt.NDArray[np.float64] = cm["pose"][c]
        heat: np.ndarray = predict(rgb)                          # (H, W) float32 [0, 1]
        _, (bev_heat,), _ = bev(UpFrame(0.0, rgb, dimg, k, (dst - st) / 1e9), [heat])
        altered = bev2costmap(bev_heat, occ.copy(), res, pose, origin)
        n = len(rows["t"])
        img = cv2.resize(overlay(rgb, heat), OVERLAY_SIZE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "overlay" / f"{n:04d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows["t"].append((log_ns - log0) / 1e9)
        rows["stamp_ns"].append(st)
        rows["occupancy"].append(altered)
        rows["origin"].append(origin)
        rows["pose"].append(pose)
        rows["speed"].append(speed_at(odom, dst))
        rows["depth_lag"].append((dst - st) / 1e9)
        if i % 25 == 0:
            print(f"  {name}: frame {i}/{len(color[::every])}", flush=True)
    arrays = {key: np.asarray(v) for key, v in rows.items()}
    np.savez_compressed(out / "frames.npz", resolution=np.float64(res), **arrays)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
    meta = {"bag": name, "frames": len(rows["t"]), "every": every,
            "checkpoint": f"{ckpt.parent.name}/{ckpt.name}", "checkpoint_sha256": sha,
            "heat_threshold": HEAT_THRESH, "costmap": f"data/synthetic/{name}/costmaps.npz",
            "exported": time.strftime("%Y-%m-%d"),
            "seconds": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {meta['frames']} frames -> {out} ({meta['seconds']} s)")
    return out


def readme_best() -> Path:
    """Checkpoint named in ``demos/README.md``'s "Best affordance model" section.

    Raises
    ------
    FileNotFoundError
        No ``- **Run:**`` line, or its ``best.pt`` isn't in ``data/runs`` (fetch it with
        ``uv run python demos/best_model.py --download``).
    """
    import re
    text = (REPO_ROOT / "demos/README.md").read_text()
    m = re.search(r"^- \*\*Run:\*\* `([^`]+)`", text, re.M)
    if m is None:
        raise FileNotFoundError("no '- **Run:**' line in demos/README.md")
    ckpt = REPO_ROOT / "data/runs" / m.group(1) / "best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} missing: uv run python demos/best_model.py --download")
    return ckpt


def main(argv: list[str] | None = None) -> int:
    """Export the given bags (default :data:`DEFAULT_BAGS`)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("bags", nargs="*", type=Path,
                   default=[REPO_ROOT / "data/bags" / b for b in DEFAULT_BAGS])
    p.add_argument("--every", type=int, default=2, help="keep every N-th up color frame")
    p.add_argument("--ckpt", type=Path, default=None,
                   help="affordance checkpoint (default: the README's best model)")
    args = p.parse_args(argv)
    if planner_goals.HEAT_PLACEHOLDER_VAL != HEAT_PLACEHOLDER_VAL:
        print("src.planner_cbf.goals.HEAT_PLACEHOLDER_VAL != src.model.bev's", file=sys.stderr)
        return 1
    ckpt = args.ckpt or readme_best()
    print(f"checkpoint: {ckpt}")
    for bag in args.bags:
        export(bag, ckpt, args.every)
    return 0


if __name__ == "__main__":
    sys.exit(main())
