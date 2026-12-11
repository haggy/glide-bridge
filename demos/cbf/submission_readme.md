# Where Can I Sit? Code for the paper's figures

`main_results.py` regenerates every figure and table in the paper from the data in
`data/cbf_frames/`. It uses no ROS, GPU or neural network.

## Running it

Python 3.10 or newer, with numpy, matplotlib and OpenCV:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main_results.py
```

This takes about 1.5 min on an 8-core desktop CPU; the planning runs use half the CPU
threads (`--jobs N` to change, `--jobs 1` for planning times measured without other runs
in parallel). It writes to `figures/`:

| File | Paper | What it shows |
|---|---|---|
| `fig_pipeline_camera.pdf` | Fig. 2a | One camera frame from the Glide with the predicted sittability heatmap |
| `fig_pipeline_plan.pdf` | Fig. 2b | The same frame's costmap: seat cells, goal region, `h = 0` boundary, CBF-RRT tree, the path (the chosen branch), robot |
| `fig_pipeline_zoom.pdf` | Fig. 2c | The same plan, 2.5 m around the robot |
| `fig_legend.pdf` | Fig. 2 | Legend for the costmap panels |
| `fig_seeds_0/1/2.pdf` | Fig. 3 | The same frame planned with RRT seeds 0, 1 and 2 |
| `fig_sequence.pdf` | Fig. 5 | Yaw rate and speed (nominal and after the safety filter) and clearance over the hallway recording (the same one as all example figures) |
| `fig_approach_ok.pdf`, `fig_approach_fail.pdf` | Fig. 6a, 6b | Two approach problems from the hallway recording (one solved, one not): the plan from where the robot was 3 s before the seat frame, and the robot's actual track over those 3 s (dashed, star = where it was at the seat frame) |
| `fig_approach_lead.pdf` | Fig. 6c | Approach success rate and median path length vs how far back the start is (1-4 s), per scene |
| `table_scenes.tex` | Table I | Per-scene success rate, planning time, path length, clearance and the share of tree motions cut short by the clearance check: one block planning from the robot's current pose, one for approach problems (start 3 s earlier) |
| `metrics.csv`, `approach.csv` | Table I | The same numbers, one file per kind of problem |
| `table_filters.tex`, `filters.csv` | Table II | No safety filter vs the CBF, all scenes together, for both kinds of problem, including how often the CBF braked |
| `fig_cbf_sweep.pdf` | Fig. 4 | Approach success, the share of tree motions cut short by the clearance check, and braking vs the CBF's look-ahead distance, for three gains, with the no-filter baseline |
| `results.json` | text | The numbers quoted in the text and captions |

Fig. 1 (photographs of the Glide) is the only figure in the paper not made by this code.

`python main_results.py --max-frames 20` runs a quick check on 20 frames per scene.
`--out DIR` writes somewhere else. The RRT seeds are fixed, so the figures come out the
same on every run, except that planning times depend on the machine. The planner also
stops after 0.25 s, so on a slower machine a problem or two may fail that succeeded in
the paper (success rates can differ by about one percentage point).

## Contents

- `src/planner_cbf/`: the planner.
  - `glide_model.py`: Glide kinematics. The person pushes; the planner sets the yaw rate
    and can brake.
  - `safety.py`: the clearance barrier `h`, the safety filters (none, and the CBF-QP that
    brakes and steers) and the QP solver.
  - `goals.py`: the goal region near the seats.
  - `rrt.py`: CBF-RRT.
  - `tracking.py`: how the robot follows the path (the tree's chosen branch).
  - `pipeline.py`: one planning step.
  - `evaluate.py`: the metrics.
  - `plot.py`, `paper_style.py`: drawing the figures.
- `src/nav/navfn.py`: grid helpers used for the goal region.
- `data/cbf_frames/<recording>/`: the planner inputs from four recordings of the real
  Glide (alpha 033) in November 2026. Each is a set of costmaps with the sittable cells
  marked, robot poses, walking speeds and small camera images with the heatmap. The
  `meta.json` in each folder names the recording, the affordance model checkpoint and
  how the frames were made.

## Where the frames come from

The frames come from the full robot recordings (ROS 2 bags, about 1 GB each), which are
not included. For each recording, every second forward-camera frame went through the
affordance model, a bird's-eye projection using the depth camera, and a costmap built
from depth. The script that does this, `demos/cbf/export_frames.py`, is in the project
repository; it is not needed to reproduce the figures.
