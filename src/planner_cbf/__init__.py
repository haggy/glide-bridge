"""CBF-RRT planner to affordance-defined goals for the Glide (ME 570 project).

The person pushes the Glide; the planner commands the yaw rate ``omega`` and can brake,
so a safety filter maps a nominal ``(v, omega)`` to a safe one with ``v`` at most the
person's speed and ``v_max``.
The pieces, each usable alone and all numpy-only (no ROS, no torch), so they run in both
the uv env and ``glide_ros``:

- :mod:`.glide_model`: unicycle kinematics with a person-set speed.
- :mod:`.safety`: the obstacle field (barrier ``h`` = clearance, m) from a costmap, the
  :class:`~.safety.SafetyFilter` interface, :class:`~.safety.NoOpFilter` (baseline) and
  :class:`~.safety.LookaheadCBF` (the CBF-QP).
- :mod:`.goals`: the goal region from the affordance heatmap's hot costmap cells.
- :mod:`.rrt`: CBF-RRT: a tree of forward-simulated, filtered motions.
- :mod:`.spline`: smoothing the tree's path into a cubic B-spline and tracking it.
- :mod:`.pipeline`: one call from (costmap with hot cells, pose) to a :class:`~.pipeline.Plan`.
- :mod:`.evaluate`: planning over exported frames (from the current pose, and approach
  problems started a few seconds earlier), and the paper's metrics.
- :mod:`.plot`: matplotlib drawing of a plan, shared by the demos.
- :mod:`.paper_style`: figure size/font settings for the IEEE paper template.

Demos: ``demos/cbf/`` (``stream_cbf.sh`` streams a bag; ``cbf_snapshot.py`` plans on
the dev sample; ``main_results.py`` makes every paper figure; ``make_submission.py``
builds the code ZIP). Only numpy, matplotlib and OpenCV are imported here, so the ZIP
runs without ROS, torch or the bags.
"""
