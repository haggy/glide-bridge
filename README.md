# local_glide_bridge

Stream camera and telemetry data from the Glide robot (Glidance alpha 2,
`alpha033`) to this laptop, view it live, and record it for training. The same
client also works against a simulator.

```
 Glide robot (ROS 2 Humble, domain 33)              laptop (no ROS needed)
  /camera_up/*, /camera_down/*, /odom, ...
        |  Cyclone DDS, robot-local only
  glide_link_relay.py  (/data/glide_link)  ==TCP 8770 over Wi-Fi==>  view_cameras.py
        JPEG color, 16-bit PNG depth (mm),                            record.py
        PNG IR/labels, JSON for everything else                       glide_bridge.GlideLink
```

The robot runs Yocto Linux with no package manager and no rosbridge, and its DDS
traffic never leaves the robot. The relay is one Python file that uses only what
the robot already has (rclpy, OpenCV, numpy), runs alongside Glidance's
`glide_launch.service` without changing it, and serves the topics a client asks for.

## Setup (laptop)

You don't need Python installed: [uv](https://docs.astral.sh/uv/) downloads the right
Python (3.12, pinned in `.python-version`) and every package into a private `.venv/`
folder inside the repo. Nothing is installed system-wide besides uv itself.

1. **Install uv** (once per computer), then open a new terminal so `uv` is on the PATH:
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Check: `uv --version`
2. **Get the code**: `git clone git@github.com:haggy/glide-bridge.git` then
   `cd glide-bridge`. (Without git or GitHub SSH keys: download the repo as a ZIP from
   GitHub, unzip it, and `cd` into the folder.) Every command below runs from this folder.
3. **Install Python and the packages**: `uv sync`. The first run downloads a few GB
   (PyTorch is the bulk; on Linux it's the CUDA build) and takes several minutes; later
   runs are instant. Re-run it after pulling changes that touch `pyproject.toml`.
4. **Check it worked**: `uv run pytest -q` should end with `passed`.

Run scripts with `uv run python <script>`; there's no environment to activate.

Notes:
- Intel Macs and Python 3.10 get no PyTorch (there are no current wheels), so the model
  code (`src/`, `demos/inference.py`) won't run there; everything else does. See
  `pyproject.toml`.
- The ROS 2 tools (`glide_bridge/ros/`) need the separate `glide_ros` conda env; see
  [ROS 2 camera streams](#ros-2-camera-streams). Running the model doesn't.

### Getting a trained model

Checkpoints aren't in git. Either:
- `uv run python demos/best_model.py --download`: fetches the current best into
  `data/runs/<run>/`. Needs rclone and access to the project Drive (`./fetch_bags.sh setup`
  once, which opens a browser sign-in).
- Or by hand: open the project Drive folder `Data/models/`, read `BEST.json` for the run
  name, download that run's `best.pt`, and save it as `data/runs/<run>/best.pt`.

## Capturing data from the robot

1. **Join the robot's network.** The robot connects to the Wi-Fi network "Glide" at
   boot. Room 209: robot at `10.42.0.45` (the default here). Room 506: `192.168.0.184`,
   so `export GLIDE_HOST=192.168.0.184` first.

2. **Optional: skip password prompts.** `ssh-copy-id root@$GLIDE_HOST`. Otherwise the
   helper asks once and reuses the connection for 10 minutes.

3. **Check the robot and stop the cloud uploader** (Glidance's service that uploads
   bags to their cloud):
   ```bash
   ./glide_robot.sh info            # boot config, service states, disk space
   ./glide_robot.sh uploader stop
   ```
   For training captures use the data-collection config (`glide_alpha2_dc.yaml`:
   640x360 color with depth registered to color, 6 fps). `info` shows which config
   booted. The normal config gives 424x240 color and 480x270 depth.

4. **Deploy and start the relay** (first time, and after any change to `robot/`):
   ```bash
   ./glide_robot.sh deploy
   ./glide_robot.sh start           # logs: ./glide_robot.sh log
   ```

5. **Look, then record:**
   ```bash
   uv run python view_cameras.py                                  # up/down RGB-D
   uv run python view_cameras.py --streams up_color segmentation
   uv run python record.py                                        # Ctrl-C to stop
   uv run python record.py --streams all --duration 300 --name hallway_01
   ```
   The viewer and recorder can run at the same time. The recorder reconnects on its
   own if the Wi-Fi drops and keeps writing the same session.

6. **When done:** `./glide_robot.sh stop`, and `./glide_robot.sh uploader start` if
   the lab wants the uploader back on.

### What gets recorded

By default `record.py` records four camera streams (`up_color`, `up_depth`,
`down_color`, `down_depth`), every frame, plus each camera's `camera_info` at 1 Hz
and the telemetry topics `/odom`, `/imu`, `/gps/fix`, `/gps/velocity`,
`/glide_mode`, `/inside_outside/is_inside`, `/brake_ratio`, `/wheels_headings`,
`/camera_*/depth_to_color` and `/tf_static`. Topics that aren't published are
reported once and recorded if they appear later.

```
data/sessions/<name>/
  meta.json                      host, topics, start/end, counts, drops, reconnects
  up_color/000000.jpg ...        frames exactly as sent (JPEG q90, or PNG with --lossless)
  up_color/index.csv             seq, ROS stamp, receive time, file, size, encodings, frame_id
  up_depth/000000.png ...        16-bit PNG, millimetres, 0 = no reading
  camera_up__color__camera_info.jsonl, odom.jsonl, ...   one JSON message per line
```

Load a depth frame in metres with
`np.asarray(Image.open(path), dtype=np.uint16) / 1000.0`. Match frames across
streams by the `stamp` column. `seq` gaps with no rate cap mean the relay had a
newer frame before the Wi-Fi link could send the old one; `meta.json` counts them.

Streams available in the `glide` preset: `up_color`, `up_depth`, `down_color`,
`down_depth`, `up_ir`, `down_ir`, `segmentation` (labels 0 other, 1 walkspace,
2 road; only published outdoors while operating) and `seg_viz`.

### On-robot bags

The robot's data-collection mode also records MCAP bags to `/data` at about 2 fps
(long-press the left button on the kickstand, or use the helper):

```bash
./glide_robot.sh bag start | bag stop
./glide_robot.sh bags                  # list with sizes
./glide_robot.sh pull-bags 3           # 3 newest finished bags -> data/bags/
```

### Data collection + local costmap (`nav` mode)

Glidance's data-collection config leaves Nav2 and the obstacle filters off, so there is
no costmap. The normal config has the costmap but only 424x240 color, and its depth
isn't registered to color. `nav` mode combines the two. It gives:

- data-collection cameras (640x360, depth registered to color, 6 fps, `_rfps` topics);
- `/bag_record` and the record button;
- plus Glidance's local costmap (`/local_costmap/costmap`: 7x7 m, 0.05 m cells, 7 Hz).

The bags also record the costmap, `/cmd_vel` and TF. `goals_orchestrator` stays off,
so Nav2 gets no goals: its controller stays idle and only the costmap runs.

Nothing in `/shared`, `bringup.sh` or the systemd units is changed. `nav config` reads
Glidance's two configs on the robot and writes a combined
`/data/glide_link/glide_alpha2_dc_nav.yaml` (`robot/make_nav_config.py`). `nav start`
runs that config **by hand, outside systemd**, in place of `glide_launch.service`.
Because of that, a reboot returns the robot to its normal boot config, and a crash
isn't restarted.

1. **Put Glide on its kickstand.** `robot_controller` is active, as in normal
   data-collection mode, so anything published on `/cmd_vel` reaches the steering and
   brakes.
2. **Stop the cloud uploader and deploy** (first time, and after any change to `robot/`):
   ```bash
   ./glide_robot.sh uploader stop
   ./glide_robot.sh deploy          # copies the relay and make_nav_config.py to /data/glide_link
   ./glide_robot.sh nav config      # builds glide_alpha2_dc_nav.yaml on the robot
   ```
3. **Switch to `nav` mode:**
   ```bash
   ./glide_robot.sh nav start       # stops glide_launch.service, launches the combined config
   ./glide_robot.sh nav status      # costmap nodes, costmap rate, map -> base_footprint TF
   ./glide_robot.sh nav log         # launch output (/data/glide_link/nav.log)
   ```
   Nav2 starts 5 s after the launch, then its nodes still have to come up. Give it
   about 20 s before running `nav status`.
4. **Record** as in [On-robot bags](#on-robot-bags): long-press the left button, or
   `./glide_robot.sh bag start | bag stop`. Then `pull-bags`. The relay
   (`./glide_robot.sh start`) also works in this mode.
5. **Switch back:** `./glide_robot.sh nav stop` ends the launch and cleans up its nodes.
   It does **not** restart `glide_launch.service`; start that by hand when wanted
   (`systemctl start glide_launch.service` on the robot). Then `./glide_robot.sh uploader start` if the lab wants the
   uploader back on. After a reboot, run `nav start` again; `nav config` only needs
   rerunning after `deploy`.

First-run checks (all of this is untested on the robot):

- `nav status` shows a `map -> base_footprint` transform; the costmap's
  `global_frame` is `map`.
- A long-press still plays the recording sound.
- `top` shows the CPU keeping up: point clouds, filters and Nav2 now run alongside
  recording.

### Keyboard steering test (`teleop`)

`robot/teleop_twist.py` publishes `geometry_msgs/Twist` on `/cmd_vel` from the arrow
keys, to test how Glide's controller reacts before the affordance model drives it. It
runs on the robot (DDS there is localhost-only), from the laptop over `ssh -t`:

```bash
./glide_robot.sh deploy            # once, and after changing robot/
./glide_robot.sh teleop            # Glide on its kickstand first
./glide_robot.sh teleop --w-step 0.2 --csv /data/glide_link/teleop.csv
python3 robot/teleop_twist.py --dry-run   # anywhere: try the keys, nothing published
```

| Key | Effect |
|---|---|
| Left / Right | steering: `angular.z` +/- `w_step` (default 0.1 rad, limit +/-0.785 = 45 deg; + = left) |
| space | steering straight |
| Up | `linear.x = 0` |
| Down / b | `linear.x` more negative / to `-brake_max` (default 0.2). **Off unless `--allow-negative`**: on Glide it drives the wheel motors backwards |
| q, Ctrl-C | quit, after sending `linear.x = 0` + straight (`--on-quit hold` keeps the current value) |

It starts at `linear.x = 0`, straight, and republishes at 10 Hz. The screen shows the
command, the nodes listening on `/cmd_vel`, other publishers (with a warning only if
one actually sends; Nav2's `controller_server` is listed but idle without a goal), and
the robot's response: `/wheels_headings` (the actuator command), `/wheels_feedback`
(measured steering, wheel speeds), `/odom` and `/brake_ratio`. `--csv` logs each change
with wall time, to line up with a bag recorded at the same time.

What the controller does with a Twist, measured on the robot (2026-12-02, kickstand, nav
mode). Glidance's `alpha_controller` reads `/cmd_vel` and publishes `/wheels_headings`
(`glide_msgs/DriveCommand`: `steering` rad, `brake_ratio_left/right` 0-100) at 30 Hz
to the motor board:

- **`angular.z` is the steering angle in rad**, passed straight through
  (`steering == angular.z`), not a turn rate. Positive = left. The measured steering
  follows within ~0.04 rad. It steers at any `linear.x`, including 0. Controller limit:
  `max_heading_angle` 0.785 rad.
- **Negative `linear.x` drives the wheel motors backwards** (on the kickstand). The
  controller publishes `/brake_ratio` (`DriveCommand`, both sides) =
  `round(-linear.x * 100)` (-0.2 -> 20, -0.5 -> 50, -1.0 -> 100), only when the value
  changes, so it stays in effect after the commands stop. Both wheels drove backwards,
  faster with each step, strong enough to move Glide on its kickstand, and stopped at 0.
  On the ground it would drive Glide backwards towards the user: don't use it there
  without someone holding the handle.
- **`linear.x >= 0` does nothing**: no braking even while the wheels roll (pushed with
  `linear.x = 0` held), so there is no speed-limit behaviour.
- **The steering joint moves but the body doesn't turn** (2026-12-02, kickstand, held
  at walking tilt, and walking): the joint encoder reached -0.66 rad for -0.7, but there
  was no force on the handle and no heading change, in both `/glide_mode` IDLE and
  OPERATING. The lab's tests in `/data/glide-transport` saw 2-3.5 deg of heading change
  for a 5 deg joint command. Until the steering gearset is fixed, use differential
  steering (next section).

### Differential steering (`diff`)

`robot/diff_drive.py` steers by driving the two wheel motors at different strengths,
forward only, while the person walks. It replaces the standard path
(`alpha_controller` -> steering joint) and **takes the same `Twist` on `/cmd_vel`**, so
teleop and, later, the affordance planner work unchanged in either mode. It owns the
motor-board serial port, so Glidance's motor-board driver must be off; it publishes
`/wheels_feedback` in its place, so `/odom` and the costmap keep working.

| | Standard | Differential |
|---|---|---|
| Start | `nav start` | `nav start --diff`, then `diff start [--armed]` |
| Actuator | steering joint, via Glidance's driver | wheel motors, `S14 L -R` over serial |
| `linear.x` | ignored if >= 0; negative drives **backwards** | assist speed 0-0.14 m/s; negative -> 0 |
| `angular.z` | steering angle, rad | yaw rate, rad/s (`--angular curvature`: `angular.z/linear.x` = curvature) |
| Teleop | `teleop` | `teleop --mode differential` |

```bash
./glide_robot.sh deploy && ./glide_robot.sh nav config   # builds both configs
./glide_robot.sh nav stop                                # if standard nav is running
./glide_robot.sh nav start --diff                        # stack without the motor driver
./glide_robot.sh diff start                              # SHADOW: reads encoders, sends nothing
./glide_robot.sh teleop --mode differential              # Up/Down assist, Left/Right yaw rate
./glide_robot.sh diff log                                # what it would send, per wheel
./glide_robot.sh diff start --armed --max-level 2        # drives the motors
./glide_robot.sh diff stop                               # sends neutral; nav stop also does this
# back to standard: nav stop, then nav start
uv run python robot/diff_drive.py --sim --demo --plot data/plots/diff_drive_sim.png   # no robot
```

**Safety.** Shadow mode is the default; `--armed` drives the motors. Arm on the
kickstand first, with someone at the power switch: on 2026-11-18 a stationary test on
alpha033 drove both wheels backwards unexpectedly
(`/data/glide-transport/one_meter_left_test/INCIDENT_2026-11-18.txt`; it also added a
start condition to `glide_launch.service`, which our `nav`/`diff` commands don't use).
The node goes neutral
(`S14 -0 0`) on: no Twist for 0.5 s, no encoder reply for 0.35 s, the person backing
up (both wheels rolling backwards; it resumes by itself 0.2 s after that stops, so
forward assist never pushes against them), a stalled wheel (level >= 4, no progress for 1.5 s: 1 s pause, then it retries),
a stalled main loop (watchdog), and on exit. It waits for still wheels before the first
drive, caps levels at `--max-level` (default 4 of 7), and never sends a reverse level.
The standard mode's `nav start` and `diff start` refuse to run while the other owns the
motor board.

**Which field drives which wheel:** `./glide_robot.sh diff wheel-test` drives
`S14 4 -0`, then `S14 0 -4`, 1.5 s each, and reports which encoder moved and which way
(lift the base so the wheels spin freely if you can; otherwise the body rolls and turns
both). On alpha033 (2026-12-02): field 1 = left wheel, field 2 = right wheel, both
forward, no cross-talk (+1154 / +1101 ticks, ~0.09 m/s at level 4 unloaded), so the
default mapping is right and `--swap-wheels` is not needed. Rerun it after any motor-board
or wiring change; with a wrong mapping the yaw loop pushes the wrong way and winds up.

**The kickstand can't show turning.** With the wheels on the floor, driving one wheel
rolls the whole body forward and drags the other wheel at the same speed (2026-12-02:
`L0 R4` gave +0.13/+0.14 m/s, `L4 R0` +0.22/+0.22), so the measured yaw stays ~0 and the
yaw loop runs to `--max-level`. Test turning on the ground with someone holding the
handle, or with the base lifted (per-wheel response only).

**Levels 1-2 are mostly deadband.** The lab saw no clear wheel response at level 1, and
on the ground needed level 4 for 6-8 rpm (~0.07 m/s). So any nonzero output starts at
`--min-level` (default 3). Strength: `--max-level` caps every wheel (default 4 of 7;
`--max-level 7` = full power); with no assist (`linear.x = 0`) a turn is one wheel
pushing, the other rolling freely.

**Shadow-mode checks** (Glide on its kickstand, `diff log` open): push the Glide
forward by hand; both `wheels` speeds must go positive (else fix `--wheel-sign`). Turn
it left by hand; `w` must go positive. Done on alpha033 2026-12-02: forward/back,
left and right turns all as expected with the default signs. `teleop`'s `/odom` line
must show `v > 0` pushed forward and `w > 0` turned left (else fix `--feedback-sign`):
confirmed 2026-12-02 with the default.

Motor-board protocol (ASCII, 115200 baud), from the lab's code and Glidance's driver:
`S14 <L> -<R>` drive levels 0-7 forward (right mirrored), `S14 -0 0` neutral, `G6 2` ->
`P6 <l> <r>` encoder counters (int16, wrapping, 5140 ticks/rev), `G16` -> `P16 <deg>`
steering joint. Glidance's driver sends its "brake ratio" as `S14 -<b> <b>`, the mirror
image of forward drive: that is why negative `linear.x` drives backwards in the standard
mode. The controller (`Params` in the code; defaults from the lab's
`model_differential_settings.json`): feedforward 55.9 levels per m/s plus PI on speed
for the common level, feedforward `k_v * b/2` per rad/s plus PI on the encoder yaw rate
for the left/right difference (capped at 4), rate-limited ramps.

## Using it from code

```python
from glide_bridge import GlideLink

link = GlideLink("10.42.0.45")                     # or "localhost" for a sim
cam = link.subscribe("/camera_up/color/image_raw", max_rate=6)
depth = link.subscribe("/camera_up/depth/image_raw")
odom = link.subscribe("/odom")

frame = cam.wait(timeout=5)       # blocks for the next frame; latest() doesn't block
rgb = frame.image                 # uint8 (H, W, 3) RGB
metres = depth.latest().image     # float32 (H, W), 0 = no reading
pose = odom.latest().image["pose"]["pose"]["position"]   # JSON topics decode to dicts
link.close()
```

`subscribe()` options: `max_rate` (Hz cap applied on the robot), `lossless` (PNG
color), `decode=False` (raw bytes via `add_listener`, as the recorder does).

## ROS 2 camera streams

Camera images travel on the **robot's own ROS 2 topics**, so the topic says which camera
a frame came from and consumers work unchanged against the live Glide:

| stream | camera | image (`sensor_msgs/Image`) | intrinsics (`CameraInfo`) |
| --- | --- | --- | --- |
| `up_color` | forward, handle height | `/camera_up/color/image_raw` | `/camera_up/color/camera_info` |
| `down_color` | ground ahead of the wheels | `/camera_down/color/image_raw` | `/camera_down/color/camera_info` |

Depth and IR follow the same pattern (`up_depth`, `down_ir`, ...; see
`glide_bridge/topics.py`). For now an MCAP replay publishes them (bag topics such as
`..._image_raw_rfps` lose the suffix); later the robot does. Needs ROS 2 Humble (the
robot's distro) in a conda env:

NOTE: You must have [Rust](https://rust-lang.org/tools/install/) installed. If not, wheels will fail to build.
After install, make sure to source (or start a new terminal session) and verify with `rustc --version`

```bash
conda env create -f env/ros_humble.yml        # once
source env/activate_ros.sh && pip install -e . --no-deps   # once
```

The env includes Ultralytics YOLO for `src/img_processing/`, with numpy kept below 2
(Humble's packages break on numpy 2). To update an existing env, run
`conda env update -n glide_ros -f env/ros_humble.yml` from a shell where
`glide_ros` is not active.

Get bags from the project's Google Drive "Data" folder with `fetch_bags.sh` (uses
[rclone](https://rclone.org), installed as a single binary in `~/.local/bin`; read-only
access with your own Google login):

```bash
./fetch_bags.sh setup        # once: sign in through the browser
./fetch_bags.sh list         # bags in the Drive folder
./fetch_bags.sh pull         # download new ones into data/bags/<recording>/ (one folder per recording)
./fetch_bags.sh get <drive URL or file id>   # a specific file from anywhere in Drive
```

Then:

```bash
./demos/stream_demo.sh data/bags/<recording>   # replay + camera window (see below)
./demos/stream_demo.sh data/bags/<recording> --rate 6 --streams up_color down_color
./demos/stream_demo.sh                        # synthetic bag: up 6 fps, down 2 fps

# or the two halves separately (two terminals, both: source env/activate_ros.sh)
python -m glide_bridge.ros.replay data/bags/<recording> --list    # topics in the bag
python -m glide_bridge.ros.replay data/bags/<recording> --loop    # recorded timing
python -m glide_bridge.ros.viewer --plot data/plots/timing.png   # window + timing report
```

Both default to `--streams up_color down_color up_depth down_depth`, which the viewer
lays out as a grid: a column per camera (forward/up left, down right) and a row per
kind (color on top, depth below, with a colorbar in metres). A third row shows
every color frame after `ObjectDetection.apply_bounding_boxes`
(`src/img_processing/obj_detection.py`); `--no-detections` turns it off. Each stream keeps its own
recorded timing (`--rate 2` plays at 2x), and the viewer updates each panel only when
that camera delivers a frame, so cameras with different rates or dropouts preview
independently. `--snapshot out.png` saves the window as it last looked, and `--record out.mp4` saves it as a video (`./demos/record_bag_video.sh BAG OUT.mp4 --rate 6` records one pass of a bag offscreen). Frames are stamped with the publish time, so the viewer can show latency.
To debug in VS Code (e.g. breakpoints in `src/img_processing/obj_detection.py`), run the
"Camera window + bag replay" launch config; it starts both under the `glide_ros` env.
`env/activate_ros.sh` uses Cyclone DDS like the robot and keeps traffic on localhost.

## Simulators

The relay runs anywhere ROS 2 does. For the old Gazebo test sim in `../Glide`
(not this robot's sensors; used only to test the pipeline):

```bash
cd ../Glide && ./sim_headless.sh            # or ./sim_run.sh
docker cp ../local_glide_bridge/robot/glide_link_relay.py glide_sim:/tmp/
docker exec -d glide_sim bash -ic 'python3 /tmp/glide_link_relay.py > /tmp/relay.log 2>&1'
cd ../local_glide_bridge
uv run python view_cameras.py --host localhost --preset sim
uv run python record.py --host localhost --preset sim --duration 20
```

The Gazebo sim can also be read through rosbridge (`--backend rosbridge`,
`../Glide/sim_bridge.sh`). The Isaac Sim twin (plan phase 3) will run the same relay.

## Layout

| Path | Contents |
| --- | --- |
| `robot/glide_link_relay.py` | relay: ROS 2 topics -> TCP, encodes images, serves many clients |
| `robot/run_relay.sh` | starts the relay with the robot service's DDS environment |
| `robot/make_nav_config.py` | runs on the robot: builds the data-collection + costmap config for `nav` mode |
| `robot/teleop_twist.py` | runs on the robot: arrow keys -> `Twist` on `/cmd_vel`, with live feedback (`glide_robot.sh teleop`, `--mode differential`) |
| `robot/diff_drive.py` | runs on the robot: `Twist` -> per-wheel drive levels over the motor-board serial port (differential steering; `glide_robot.sh diff`), shadow mode unless `--armed` |
| `glide_robot.sh` | laptop helper: deploy/start/stop relay, uploader, bags, `nav` mode (`--diff`), `diff` steering, teleop, info |
| `fetch_bags.sh` | download bags from the project Google Drive (rclone) |
| `glide_bridge/ros/` | ROS 2 nodes: MCAP replay onto the robot's camera topics, matplotlib stream viewer |
| `demos/` | runnable visual checks (`stream_demo.sh`, synthetic bag generator) |
| `env/` | ROS 2 Humble conda env and activate script |
| `record.py` | session recorder |
| `view_cameras.py` | live matplotlib viewer |
| `glide_bridge/link.py` | `GlideLink` client, `TopicFeed` |
| `glide_bridge/topics.py` | stream presets (`glide`, `sim`) and telemetry topic list |
| `glide_bridge/decode.py`, `client.py` | rosbridge decoding and client (Gazebo sim) |
| `tests/` | framing and decoding tests |

## Troubleshooting

- **`Could not connect`**: the relay isn't running (`./glide_robot.sh status`) or the
  laptop isn't on the "Glide" network (`ping $GLIDE_HOST`).
- **A panel stays on "no publisher yet"**: the topic doesn't exist in the running
  config, e.g. segmentation indoors, or a CARLA overlay is running instead of the
  normal service. `./glide_robot.sh log` shows what the relay subscribed to.
- **Relay sees no topics at all**: it must use the same DDS settings as the stack.
  `run_relay.sh` assumes the normal service (Cyclone, localhost). For CARLA overlays,
  see the comment at the top of `run_relay.sh`.
- **`nav status`: no costmap messages.**
  - If there is no `map -> base_footprint` transform, the costmap can't activate.
    Check `nav log`. The fix is `global_frame: odom` for the local costmap.
  - If the controller_server node is missing, Nav2 hasn't started yet, or it failed:
    see `nav log`.
- **`nav stop`: `glide_launch.service` stays inactive.** The service only starts if
  `/run/glide-transport/ALLOW_NAVIGATION` exists (see the Glide Troubleshooting Log).
  Create the flag, or reboot.
- **Low frame rate or many drops**: lower `--rate`, record fewer streams, or move
  closer to the access point. The robot's cameras run at 6 fps in both configs.
