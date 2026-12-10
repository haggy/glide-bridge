# glide-bridge: working rules

Project context: EC518 final project, "Where Can I Sit?" (instruction-conditioned
sittability affordances for the Glide mobility aid). This repo moves Glide camera and
telemetry data to a laptop and, via ROS 2, into the perception pipeline.

## Code quality

- **Type annotations on every function signature**, including `__init__`, private
  helpers, callbacks and `-> None`. We own all the code here: if you touch a function
  without annotations, add them.
- **Annotate variables whose type isn't obvious** from the right-hand side, especially
  array-like values: `img: np.ndarray = ...` vs `img: torch.Tensor = ...`, dtype/shape
  in a trailing comment when it matters (`# (H, W, 3) uint8 RGB`).
- **numpy-style docstrings** (`Parameters`, `Returns`, `Raises`, `Notes`, `Examples`
  sections). Put math in `Notes` with plain-text or LaTeX-ish formulas, e.g.
  `depth_m = raw_mm / 1000`, and state units (m, mm, s, ns) and frame conventions.
- Files keep `from __future__ import annotations` so annotations work on the robot's
  Python 3.11 and the laptop's 3.12.

## Testing preference

- For now, prefer **runnable, visual checks** over unit tests: scripts that stream
  frames live ("video"), save matplotlib plots (timing, histograms, overlays), or print
  a short summary you can eyeball. Put these under `demos/` or as `--plot`/`--snapshot`
  options on the tool itself, and say in the docstring how to run them.
- Unit tests (`tests/`, pytest) will be written later; don't add new ones unless asked.
  Keep the existing ones passing.

## Environments

- `uv` venv (`.venv`, Python 3.12): non-ROS tools (`view_cameras.py`, `record.py`,
  `glide_bridge` client code). No ROS needed.
- The uv `model` group (torch, torchvision, ultralytics) has a separate **Intel Mac**
  branch: PyTorch's last x86_64 macOS release is torch 2.2.2 / torchvision 0.17.2, built
  against numpy 1.x, so on Intel Macs the uv env also pins `numpy<2` and
  `opencv-python<4.12`. Everywhere else it's torch 2.15 with numpy 2. Code under `src/`
  must therefore run on both torch 2.2 and 2.15, and on numpy 1.26 and 2.x.
- Conda env `glide_ros` (`env/ros_humble.yml`, ROS 2 Humble from RoboStack, Python
  3.11): everything under `glide_bridge/ros/` and the ROS scripts. Humble matches the
  robot. Activate with `source env/activate_ros.sh`.
- `glide_ros` must keep **numpy < 2** (RoboStack Humble is built against 1.x). When
  adding pip packages there (e.g. ultralytics), pin `numpy<2` and any dep that would
  force numpy 2 (`opencv-python<4.12`); check with `pip install --dry-run` first.
- `glide_ros` pins the **pthreads build of OpenBLAS** (`libopenblas=*=*pthreads*`). The
  default OpenMP build loads conda's libomp with numpy, pip torch loads its own OpenMP,
  and the two segfault together (it shows up as the viewer crashing once detection
  runs). If a segfault appears with torch, check `OMP_NUM_THREADS=1` first: if that
  fixes it, it's duplicate OpenMP runtimes again.
- VS Code debugging of ROS code: `.vscode/launch.json` ("Camera window + bag replay")
  runs under `glide_ros` via `env/vscode_env.sh`, which exports the activated env to
  `.vscode/ros.env` + `.vscode/ros-python` (git-ignored, regenerated each launch).
- Never import `rclpy` from modules the uv env loads; ROS code lives in
  `glide_bridge/ros/` only.

## Getting data (bags from Google Drive)

- Use `./fetch_bags.sh` (rclone, binary at `~/.local/bin/rclone`, remote `glide_gdrive`,
  read-only scope) to download MCAP bags into `data/bags/`. Don't try the Google Drive
  connector's download tool for bags: it returns file content inline as base64, and
  bags are hundreds of MB.
  - `./fetch_bags.sh list` / `pull [name-substring]` / `get <Drive URL or file id>`.
  - Default source is the project Drive folder "Data"
    (id `1TNXE_c0k8CZVG0gO_6XvGgu1yogj4COo`); override with `GLIDE_DRIVE_FOLDER`.
  - If it says the remote is missing or the token expired, the user must run
    `./fetch_bags.sh setup` themselves (browser sign-in), e.g. `! ./fetch_bags.sh setup`.
- The Drive connector is still fine for metadata/search (finding new bag file ids).
- The `glide_gdrive` remote uses rclone's shared Google client_id, which rclone says is
  being retired during 2026. If downloads start failing with auth/quota errors, the fix
  is the user's own client_id (https://rclone.org/drive/#making-your-own-client-id),
  then `rclone config update glide_gdrive client_id=... client_secret=...` + `setup`.
- Layout: `data/bags/<recording>/<recording>_N.mcap` (rosbag2 splits long recordings;
  a bag is the folder). Pass the folder to the replay to play all parts in order, or one
  file to play just that part. `fetch_bags.sh` files downloads this way.
- Known bags: the "Rosbag descriptions" section of **`demos/README.md`** is the catalogue
  (scene description, recorded length, video length at 6 fps, per-topic message counts and
  sizes). Keep it current: whenever bags are added to or removed from `data/bags/` (after a
  `fetch_bags.sh pull`/`get`, or a new capture), refresh it in the same session:
  1. `uv run python demos/bag_descriptions.py`. It rewrites all tables, keeps the
     hand-written Scene / RGB stream / Notes text, drops bags that are gone, caches stats
     in `data/bags/bag_stats.json`, and prints which bags still need descriptions.
  2. For each bag it lists, look at `data/plots/bag_sheets/<bag>_up.jpg` (and `_down.jpg`;
     12 evenly spaced frames) and replace its three `TODO`s in the README: a short scene
     label for the overview table, a one-sentence description of the RGB stream (the kind
     of space and the seating/furniture in view, e.g. "Lecture hall: tiered seating,
     lectern, rolling office chairs"), and notes (recording mode, stationary or not,
     camera dropouts such as one color stream far shorter than the other).
  3. Re-run the script; it should report no TODOs. Use `--rescan` if the format of the
     stats changes, `--sheets` to redo every contact sheet.
- Older bags no longer in `data/bags/`: `rosbag2_alpha_033_2026-11-12_20-39-49` (180 s
  hallway, up color dropped to 13 frames) and `..._2026-11-12_21-10-16` (`_1` only, 13.7 s;
  `_0` was never finalized). Neither is on Drive any more.
- Forward-camera frames missing from bags (2026-11-17 finding, still being investigated):
  both cameras run at 6 fps (`camera_info` ~5.7-6 Hz each). The on-robot reducer keeps a
  color/depth pair only when their stamps are within ~10 ms. The up camera's depth stamp
  often sits ~33 or ~65 ms behind color for long stretches, so those pairs are dropped.
  The down camera stays within ~1 ms. Plot: `data/plots/color_depth_sync.png`. The robot
  filesystem copy (`data/robot_fs/onboard_codes.zip`, from Jiatong, contains secrets) is
  from ~May 2026, before the July collection-config changes.
- Bags can come off the robot unfinalized. A file whose last 8 bytes aren't the MCAP
  magic (`89 4d 43 41 50 30 0d 0a`) is incomplete; check before debugging the replay.

## Affordance models

- Training runs live in `data/runs/<run>/` (`best.pt`, `log.csv`, previews). The current
  best is named in the "Best affordance model" section of **`demos/README.md`**, which
  `demos/best_model.py` maintains (pointer, metrics, ranking of all runs, Drive link).
- `demos/README.md` sections between `<!-- <script>: begin/end -->` comments belong to that
  script: change them by re-running it, not by hand (except the hand-kept Notes/description
  lines the scripts preserve). Text outside the fences is hand-written.
- After a training run finishes, run `uv run python demos/best_model.py` so the ranking
  includes it. If the new run ranks first, tell the user and ask before `--set`, and fill in
  its Notes line (what changed in that run).
- Moving models to and from the project Drive folder "models" is the `best-model` skill
  (`.claude/skills/best-model/`). Download the latest best on any machine with
  `uv run python demos/best_model.py --download` (follows `models/BEST.json`; read-only
  remote `glide_gdrive` from `fetch_bags.sh setup` is enough). Upload with `--upload`, which
  needs the write-scope remote `glide_gdrive_rw` (the user creates it once with
  `! uv run python demos/best_model.py setup`) and moves `BEST.json`. Never move checkpoints
  through the Drive connector.
- The viewer and `stream_demo.sh` load the newest `best.pt` unless `AFFORDANCE_CKPT` /
  `--affordance PATH` is given, which isn't necessarily the README's best.

## Steering and the planner (commands that move the robot)

Details: README "Keyboard steering test" / "Differential steering", and the docstrings of
`robot/diff_drive.py` and `robot/teleop_twist.py` (lab findings 2026-11-18 and 2026-12-02).

- **Never run anything that can drive the wheels without the user's explicit go-ahead
  in that same request**: `diff start --armed`, `diff wheel-test`, `teleop` with
  `--allow-negative`, a planner publishing on `/cmd_vel` while `diff_drive` is armed or
  while standard `nav start` is running. Shadow mode (`diff start` without `--armed`),
  `--sim`, `--dry-run` and `status`/`log` commands are fine. Approval for one test doesn't
  carry over to the next.
- Safety setup the lab uses: kickstand first, someone at the power switch when armed;
  ground tests only with someone holding the handle. On 2026-11-18 a stationary test
  drove both wheels backwards unexpectedly.
- **Steer with differential mode** (`nav start --diff`, then `diff start`): the steering
  joint moves but doesn't turn the body (alpha033, 2026-12-02). In this mode the
  planner's `Twist` on `/cmd_vel` means `linear.x` = assist speed, m/s, `[0, 0.14]`
  (negative -> 0) and `angular.z` = yaw rate, rad/s, +-0.6, + = left
  (`--angular curvature`: `angular.z / linear.x` = path curvature).
- **Standard mode means something else** for the same Twist: `angular.z` = steering
  angle (rad), and **negative `linear.x` drives the wheels backwards** towards the user,
  latched until another value is sent. A planner must never send negative `linear.x`.
- Publish continuously (~10 Hz): `diff_drive` goes neutral after 0.5 s without a Twist.
  It also goes neutral when the person backs up, on a stalled wheel, or on lost encoder
  replies; levels 1-2 are deadband (output starts at level 3, cap `--max-level` 4 of 7),
  so actuation is coarse.
- Turning can't be judged on the kickstand: one driven wheel drags the other, so yaw reads
  ~0 and the yaw loop winds up to the cap. Rerun `diff wheel-test` (with go-ahead) after
  any motor-board or wiring change.
- Where code runs: the robot's DDS is localhost-only and the relay (port 8770) is
  read-only, so the laptop can't publish `/cmd_vel`. Robot-side nodes (like
  `teleop_twist.py`, `diff_drive.py`) use Python 3.11 with rclpy, numpy and the stdlib
  only, deployed with `./glide_robot.sh deploy`. A laptop -> robot path (goal or Twist)
  would need adding to the relay.
- Unknown costmap cells (-1) are treated as **free** for now (`UNKNOWN_COST = 1` in
  `src/nav/navfn.py`; `step_costs(unknown=...)` / `navfn_demo.py --unknown` to change):
  the Glide costmap leaves most cells unknown and that hasn't been debugged yet. Don't
  "fix" it by blocking or penalising unknown space without asking.
- Frames: the README says the costmap's `global_frame` is `map`; the bags' costmap
  messages say `odom`. Check before a planner combines costmap cells with `/odom` poses.

## ME 570 paper (CBF-RRT planner, `src/planner_cbf/`)

Second course project on the same platform: "Where Can I Sit? Safe Path Planning to
Affordance-Defined Goals" (proposal: Google Doc `1SpTPbOpHBfCVYwiT-REY7M3zPRX3QFQECOPXVWw4V7g`).
It runs on real Glide data instead of the proposal's simulated rooms. The final submission
is a 6-8 page two-column paper in the course's IEEE template (`ieeeconf`), plus a ZIP
whose `main_results.py` regenerates **all** figures and whose `readme.md` says how to run
it (dependencies included). Details: "Paper figures and the code ZIP" in `demos/README.md`.

- Every paper figure/table is produced by `demos/cbf/main_results.py`. Don't make paper
  figures any other way; add a function there instead. Build and test the ZIP with
  `demos/cbf/make_submission.py`, which runs it in a clean venv.
- `src/planner_cbf/` and `main_results.py` must import only numpy, matplotlib, OpenCV and
  `src/nav/navfn.py`: no torch, ROS, mcap or `src.model`. Perception runs once, on our side,
  in `demos/cbf/export_frames.py`. The ROS live figure is `glide_bridge/ros/cbf_viewer.py`.
- Figures are made at final size with `src/planner_cbf/paper_style.py` (3.5 in column /
  7.16 in text, 8 pt serif, vector PDF, TrueType fonts), one PDF per `\subfloat` panel.
- Keep results reproducible: fixed RRT seeds, and pin `EXAMPLE_FRAME` (and `APPROACH_OK` /
  `APPROACH_FAIL`) in `main_results.py` once the text refers to a frame.
- The paper's LaTeX is `paper/main.tex` (course template, see `paper/README.md`). It reads
  generated figures and tables from `../figures/`; never copy them into `paper/`.
- Paper prose is the user's: the course allows LLM help only sparingly. Supply figures,
  numbers (`results.json`) and method details; don't draft paper text unless asked.
- Safety filters take and return a Twist `(v, omega)`: `NoOpFilter` (`"noop"`, baseline)
  and `LookaheadCBF` (`"cbf"`: CBF-QP on clearance at the robot and `l` m ahead; brakes and
  steers; design in the `safety.py` docstring). New filters register in `safety.FILTERS`.
  The Glide has brakes, so the filter may lower `v` but never raise it. Paper figures use
  `cbf` with its defaults (`l` = 0.5 m, `alpha` = 1/s, `kappa` = 0.25, chosen from the
  sweep in `fig_cbf_sweep`); `noop` is the comparison baseline. The costmap is
  assumed already inflated by the Glide's outer radius (user to verify), so `r_o` = the
  `margin` buffer only.

## ROS conventions

- Camera topics are the **robot's own names** from `PRESETS["glide"]` in
  `glide_bridge/topics.py`: e.g. `up_color` (forward camera) on
  `/camera_up/color/image_raw` + `/camera_up/color/camera_info`, `down_color` on
  `/camera_down/...`. The topic identifies the camera. Sources (MCAP replay now, live
  Glide later) publish there, and consumers subscribe by stream name, so moving to the
  robot needs no remapping. Bag topics like `..._rfps` are republished without the suffix.
  (This replaced an earlier single `/camera_raw` topic.)
- Only one source should publish on the camera topics at a time. Two replays (or a
  replay plus the robot) on the same `ROS_DOMAIN_ID` interleave their frames in the
  viewer. Before debugging a "wrong images" report, check
  `ps -eo pid,args | grep glide_bridge.ros.replay` for leftover replays.
- Streams are independent: different rates and dropouts per camera are normal; never
  assume frames from two cameras arrive paired.
- Sensor QoS: best effort, keep last, small depth, so slow consumers drop frames
  instead of queueing them.
- Data files (`data/`, `*.mcap`) stay out of git.
