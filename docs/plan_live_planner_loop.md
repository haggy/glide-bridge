# Plan: closing the loop (live robot data -> planner -> teleop -> Glide)

Drafted 2026-12-03. Status: proposal, to be sliced into tasks.

Goal: run the affordance + navfn pipeline on live robot data on the laptop, and steer
the Glide with its output, reusing the existing pieces (relay, viewer, `teleop_twist.py`,
`diff_drive.py`) rather than writing new ones. The human keeps control of speed and can
nudge or override steering at any time.

```
robot:  cameras, /odom, costmap -> glide_link relay (+ costmap PNG)  --Wi-Fi-->  laptop: live_source -> ROS topics
laptop: viewer / affordance worker / navfn  -- "t angular_z" lines --ssh-->  robot: teleop (+ planner input) -> /cmd_vel -> diff_drive
```

## Where things stand

- **Robot relay** (`robot/glide_link_relay.py`, TCP 8770) can already serve any topic on
  request: color as JPEG, depth as PNG16, anything else as JSON. Rates are capped per
  topic and only the newest message is kept per client. It is read-only (laptop -> robot
  is subscribe requests only).
- **Laptop client** (`glide_bridge/link.py`) is used by `view_cameras.py` and `record.py`.
- **Nothing republishes live relay data as ROS topics on the laptop.** Only
  `glide_bridge/ros/replay.py` publishes them (from bags). The viewer, the affordance
  worker and navfn all consume ROS topics.
- **Planner** (`src/nav/navfn.py`) runs in the viewer's affordance worker with `--navfn`
  (`demos/stream_demo.sh`). It displays the `angular.z` it would send but publishes
  nothing.
- **Teleop** (`robot/teleop_twist.py`) runs on the robot over `ssh -t`. It needs a TTY and
  uses step-based keys (each press = one `w_step`), so planner output can't simply be piped
  into its stdin.
- The robot's DDS is localhost-only: the laptop can't publish `/cmd_vel` directly.

## Part A: robot -> laptop (live data as ROS topics)

Minimal topics for the current pipeline:

| Topic | Used for | Relay encoding / rate | Approx. bandwidth |
|---|---|---|---|
| `/camera_up/color/image_raw` | heatmap model | JPEG, 6 Hz | ~0.3 MB/s |
| `/camera_up/depth/image_raw` | BEV projection | PNG16, cap ~3 Hz (worker runs ~3 Hz) | ~1 MB/s |
| `/camera_up/color/camera_info` | BEV intrinsics | JSON, 1 Hz | tiny |
| `/odom` | pose for `bev2costmap` and `steer` | JSON, ~20 Hz | tiny |
| `/local_costmap/costmap` | planner grid | **new: PNG of `occupancy + 1` (uint8)** | tens of KB/msg vs ~0.5-1 MB as JSON |

Not needed yet:
- `/tf`: the camera mount is the constant `CAM_IN_BASE` in `src/model/bev.py`, and `/odom`
  gives odom -> base_footprint. Needed only if the costmap turns out to be in `map`
  (then map -> odom).
- `/tf_static`: worth grabbing once to check `CAM_IN_BASE` against the robot's URDF.
- Optional for display: `/diff_drive/status`.

### A1. Relay: compact costmap encoding (done 2026-12-03, not yet deployed to the robot)
- Add an `OccupancyGrid` encoding to `glide_link_relay.py`: PNG of `data + 1` as uint8
  (-1 unknown -> 0), with width/height/resolution/origin/frame_id in the JSON header.
- Matching decode in `glide_bridge/decode.py`, plus a round-trip test next to the
  existing ones.
- Needs `./glide_robot.sh deploy` + relay restart. Can't move the robot.

### A2. Laptop: `glide_bridge/ros/live_source.py` (done 2026-12-03)

Also done: `glide_bridge/ros/link_viewer.py` (camera, raw costmap, per-topic rate table,
odom/costmap/camera/tf details) and `demos/link_demo.sh` (simulated robot from a bag:
replay + real relay on domain 33, laptop side on domain 0; `--robot` for the real one).
The costmap encoding is opt-in per subscription (`grid_png`), so `record.py` still gets JSON.

- The live twin of `replay.py`: connects to the relay, subscribes to the table above,
  and republishes on the **same topic names and QoS** as the replay, so the viewer and
  planner run unchanged on a bag or the robot.
- Keep the robot's header stamps (the worker pairs color/depth/odom/costmap by stamp).
- Runs in `glide_ros` (imports the non-ROS `glide_bridge.link`, which is fine).
- `--streams` / rate caps as options; a `glide_robot.sh` or `demos/` wrapper like
  `stream_demo.sh` but live.
- Can't move the robot.

### A3. First live run (viewer only, nothing commanding)
- `live_source` + `viewer --streams up_color --affordance --costmap --navfn`.
- Answers: the **costmap frame** (`map` vs `odom`; README and bags disagree), live
  latency end to end, whether the worker keeps ~3 Hz, and how often hot cells appear.
- Can't move the robot.

## Part B: laptop -> robot (planner commands through teleop)

### B1. Planner output from the viewer
- `viewer --planner-out PATH|-`: on each navfn update, write one line
  `t_robot_stamp angular_z cost_here arrived` (newline-delimited, flushed).
- Still publishes nothing on ROS.

### B2. Transport over SSH (no relay change)
- `glide_robot.sh teleop --planner`: opens a second SSH channel that feeds the laptop's
  planner lines into a FIFO (or a localhost port) on the robot, alongside the usual
  `ssh -t` teleop session.

### B3. Teleop: planner input next to the keyboard (differential mode only)
- Teleop stays the **only** `/cmd_vel` publisher and keeps all its safety: steady rate (so
  `diff_drive` doesn't go neutral), `angular.z` cap, no negative `linear.x`, zeros on
  quit, foreign-publisher warning, CSV log.
- **Speed stays human**: Up/Down set the assist speed as now; the planner never sets
  `linear.x`.
- **Steering from the planner**: `angular.z = planner + human offset` (Left/Right nudge),
  clamped to `w_max`. Alternative to decide: a key press overrides the planner for N s.
- **Enable key** (e.g. `p`) toggles planner input; starts **off**.
- **Stale timeout** (~1 s, measured with robot-side receive time): the planner's part goes
  to 0 and the display shows it.
- **Refuse** planner input in `--mode standard` (there `angular.z` is a steering angle).
- Display line: planner value, age, enabled/stale; CSV logs planner and human parts
  separately.

### B4. Test ladder
1. `teleop --dry-run` with planner lines from a bag replay (no ROS on the robot side).
2. On the robot, `diff start` in **shadow mode** (not armed): watch what `diff_drive`
   would do.
3. Armed on the kickstand, then on the ground with someone at the handle. **Each armed
   step needs the user's explicit go-ahead** (CLAUDE.md, "Steering and the planner").

## Open questions
- Costmap frame: `map` or `odom` live? (A3)
- Nudge (offset) vs override for human steering keys? (B3)
- Closed-loop latency: Wi-Fi up + worker (~350 ms) + SSH back. Is ~3 Hz steering enough,
  or does navfn need to move robot-side (numpy-only, already possible) with only the goal
  cells sent from the laptop? A later `/planner/cmd_vel` topic input in teleop would cover
  that.
- navfn timing on the robot's ARM CPU (~70 ms on the desktop's Ryzen 7 3800X).
- Depth bandwidth on the lab Wi-Fi; drop to 2-3 Hz or downsample if needed.
