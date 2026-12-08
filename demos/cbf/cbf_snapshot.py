#!/usr/bin/env python3
"""CBF-RRT on one dev sample: heatmap -> seat cells -> goal region -> tree -> path spline.

The offline check of :mod:`src.planner_cbf` (no ROS, no bag streaming): the same planner
and drawing as ``demos/cbf/stream_cbf.sh``, on ``data/nav/dev_samples/<n>``. Panels:

1. The up camera frame with the predicted heatmap.
2. The costmap with seat cells (cyan), goal region (green), ``h = 0`` (red dashed), the
   CBF-RRT tree (gray), the chosen branch (orange) and the path spline (blue; red where
   it dips below ``h = 0``), the robot (red) and the tracking lookahead point.
3. The same, zoomed on the robot.

Run (uv env, from the repo root)::

    uv run python demos/cbf/cbf_snapshot.py                    # dev sample 1, window
    uv run python demos/cbf/cbf_snapshot.py --save data/plots/cbf_snapshot.png
    uv run python demos/cbf/cbf_snapshot.py --seeds 6 --save data/plots/cbf_seeds.png
    uv run python demos/cbf/cbf_snapshot.py --v-plan 0.8 --reach 0.6

``--seeds N`` plans N times with different random seeds (one panel each) to show how much
the tree varies; it prints success rate and timing.

Notes
-----
The safety filter is :class:`src.planner_cbf.safety.NoOpFilter` (pass-through) until the
speed-independent CBF exists; ``--filter`` picks another registered one.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.model.bev import UpFrame, bev, bev2costmap  # noqa: E402
from src.model.infer import overlay  # noqa: E402
from src.nav.dev_sample import load  # noqa: E402
from src.planner_cbf.glide_model import GlideLimits  # noqa: E402
from src.planner_cbf.pipeline import Plan, plan  # noqa: E402
from src.planner_cbf.plot import draw_plan, summary  # noqa: E402
from src.planner_cbf.rrt import RRTParams  # noqa: E402
from src.planner_cbf.safety import FILTERS, make_filter  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Plan on one dev sample and plot it."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("sample", nargs="?", type=Path, default=Path("data/nav/dev_samples/1"))
    p.add_argument("--filter", default="noop", choices=sorted(FILTERS))
    p.add_argument("--reach", type=float, default=1.0, help="goal radius around seats, m")
    p.add_argument("--v-plan", type=float, default=GlideLimits().v_plan,
                   help="rollout speed, m/s")
    p.add_argument("--v-max", type=float, default=GlideLimits().v_max,
                   help="speed bound the filter must hold for, m/s")
    p.add_argument("--iters", type=int, default=RRTParams().max_iter)
    p.add_argument("--budget", type=float, default=1.0, help="planning time limit, s")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=1, help="plan with this many seeds")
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
    lim = GlideLimits(v_max=args.v_max, v_plan=args.v_plan)
    base = RRTParams(max_iter=args.iters, time_budget_s=args.budget, seed=args.seed)
    safety = make_filter(args.filter)
    plans: list[Plan] = []
    for k in range(args.seeds):
        pl = plan(altered, s.origin, s.resolution, s.pose, safety, lim,
                  replace(base, seed=args.seed + k), reach_m=args.reach)
        plans.append(pl)
        print(f"seed {args.seed + k}: " + summary(pl).replace("\n", " | "))
    ok = [pl for pl in plans if pl.rrt.success]
    print(f"{len(ok)}/{len(plans)} found a path; rrt "
          f"{np.median([pl.ms['rrt'] for pl in plans]):.0f} ms median; "
          f"{int(plans[0].seats.sum())} seat cells, {int(plans[0].goals.sum())} goal cells")

    if args.save is None:
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)   # cv2's Qt plugins break pyplot's
    import matplotlib
    if args.save is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.seeds == 1:
        fig, ax = plt.subplots(1, 3, figsize=(20, 6.5))
        ax[0].imshow(overlay(s.rgb, s.heat))
        ax[0].set_title("up camera + heatmap")
        ax[0].axis("off")
        draw_plan(ax[1], plans[0])
        draw_plan(ax[2], plans[0], title="zoom on the robot (3 m)", view_m=3.0)
    else:
        cols = min(3, args.seeds)
        rows = -(-args.seeds // cols)
        fig, axs = plt.subplots(rows, cols, figsize=(6.5 * cols, 6.2 * rows), squeeze=False)
        for a, pl, k in zip(axs.ravel(), plans, range(args.seeds)):
            draw_plan(a, pl, title=f"seed {args.seed + k}\n" + summary(pl).split("\n")[1])
        for a in axs.ravel()[args.seeds:]:
            a.axis("off")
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
