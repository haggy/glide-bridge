#!/usr/bin/env python3
"""Navigation-function demo on a dev sample: seats -> goal cells -> cost-to-goal field -> heading.

Panels:

1. The up camera frame with the predicted heatmap.
2. The costmap after ``bev2costmap``: seat (hot) cells cyan, goal cells (free space within
   ``--reach`` of a seat) green, robot red.
3. The field ``D`` (cost-to-goal, m), downhill arrows, the traced lookahead path (blue)
   and the desired heading (blue arrow; the red arrow is the robot yaw), with the ``angular.z`` it would send.

Run (uv env, from the repo root)::

    uv run python demos/navfn_demo.py                       # dev sample 1, opens a window
    uv run python demos/navfn_demo.py --save data/plots/navfn_demo.png
    uv run python demos/navfn_demo.py --unknown 2 --reach 0.6 --lookahead 1.2

Notes
-----
Coordinates are odom metres; both grids are drawn with +y up. The field is computed in
the costmap's frame, so pose and costmap must share it (the dev sample's do).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.bev import HEAT_PLACEHOLDER_VAL, UpFrame, bev, bev2costmap  # noqa: E402
from src.model.infer import overlay  # noqa: E402
from src.nav.dev_sample import load  # noqa: E402
from src.nav.navfn import UNKNOWN_COST, cost_to_goal, gradient, seat_goals, steer, step_costs  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Compute the field for one dev sample and plot it."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("sample", nargs="?", type=Path, default=Path("data/nav/dev_samples/1"))
    p.add_argument("--reach", type=float, default=1.0, help="goal radius around seats, m")
    p.add_argument("--unknown", type=float, default=UNKNOWN_COST,
                   help="cost of unknown cells: 1 = free (default), >1 avoid, inf = blocked")
    p.add_argument("--cost-scale", type=float, default=4.0, help="extra cost at occupancy 98")
    p.add_argument("--lookahead", type=float, default=0.8, help="lookahead along the path, m")
    p.add_argument("--save", type=Path, default=None, help="save the figure instead of showing it")
    args = p.parse_args(argv)
    if not args.sample.is_dir():
        print(f"error: no dev sample folder {args.sample}", file=sys.stderr)
        return 1

    s = load(args.sample)
    frame = UpFrame(0.0, s.rgb, (s.depth_m * 1000).astype(np.uint16), s.k,
                    s.meta["offsets_ms"]["depth"] / 1000)
    _, (bev_heat,), _ = bev(frame, [s.heat])
    altered: npt.NDArray[np.int8] = bev2costmap(
        bev_heat, s.occupancy.copy(), s.resolution, s.pose, s.origin)
    seats: npt.NDArray[np.bool_] = altered == HEAT_PLACEHOLDER_VAL     # (H, W)

    t0 = time.perf_counter()
    cost = step_costs(altered, cost_scale=args.cost_scale, unknown=args.unknown)
    goals = seat_goals(seats, cost, s.resolution, reach_m=args.reach)
    D = cost_to_goal(cost, goals, s.resolution)
    grad = gradient(D)
    cmd = steer(D, s.origin, s.resolution, s.pose, lookahead_m=args.lookahead, grad=grad)
    ms = 1e3 * (time.perf_counter() - t0)
    print(f"{int(seats.sum())} seat cells, {int(goals.sum())} goal cells, "
          f"{np.isfinite(D).mean():.0%} of cells reach a goal; {ms:.0f} ms")
    print(f"robot: D = {cmd.cost_here:.2f} m, heading error {math.degrees(cmd.heading_error):+.0f} deg"
          f" -> angular.z = {cmd.angular_z:+.2f} rad/s{'  (arrived)' if cmd.arrived else ''}")

    if args.save is None:
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)   # cv2's Qt plugins break pyplot's
    import matplotlib
    if args.save is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = altered.shape
    ox, oy, res = float(s.origin[0]), float(s.origin[1]), s.resolution
    ext = (ox, ox + w * res, oy, oy + h * res)
    x, y, yaw = (float(v) for v in s.pose[:3])

    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    ax[0].imshow(overlay(s.rgb, s.heat))
    ax[0].set_title("up camera + heatmap")
    ax[0].axis("off")

    occ_rgb = np.full((h, w, 3), 0.5)                                 # unknown gray
    known = altered >= 0
    occ_rgb[known] = plt.get_cmap("viridis")(altered[known] / 100.0)[:, :3]
    occ_rgb[goals] = (0.2, 0.9, 0.2)
    occ_rgb[seats] = (0.0, 1.0, 1.0)
    ax[1].imshow(occ_rgb, origin="lower", extent=ext, interpolation="nearest")
    ax[1].set_title(f"costmap: seats (cyan), goals within {args.reach} m (green)")

    Dm = np.ma.masked_invalid(D)
    im = ax[2].imshow(Dm, origin="lower", extent=ext, cmap="magma_r", interpolation="nearest")
    fig.colorbar(im, ax=ax[2], fraction=0.046, label="cost-to-goal D (m)")
    gu, gv = grad
    step = 6
    rr, cc = np.mgrid[step // 2:h:step, step // 2:w:step]
    U, V = -gu[rr, cc], -gv[rr, cc]
    n = np.hypot(U, V)
    ok = np.isfinite(D[rr, cc]) & (n > 0) & ~goals[rr, cc]
    ax[2].quiver(ox + (cc[ok] + 0.5) * res, oy + (rr[ok] + 0.5) * res, U[ok] / n[ok], V[ok] / n[ok],
                 color="0.85", scale=40, width=0.003)
    ax[2].plot(cmd.path_xy[:, 0], cmd.path_xy[:, 1], "-", color="royalblue", lw=3)
    ax[2].set_title(f"field + downhill; angular.z = {cmd.angular_z:+.2f} rad/s "
                    f"(error {math.degrees(cmd.heading_error):+.0f} deg)")

    for a in ax[1:]:
        a.add_patch(plt.Circle((x, y), 0.2, fill=False, color="red", lw=2))
        a.arrow(x, y, 0.5 * math.cos(yaw), 0.5 * math.sin(yaw), color="red", width=0.02,
                length_includes_head=True)
        a.set_xlabel("odom x (m)")
        a.set_ylabel("odom y (m)")
    ax[2].arrow(x, y, 0.6 * math.cos(cmd.heading_des), 0.6 * math.sin(cmd.heading_des),
                color="royalblue", width=0.03, length_includes_head=True)
    fig.tight_layout()
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=80)
        print(f"saved {args.save}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
