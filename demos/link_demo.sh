#!/usr/bin/env bash
# Check the robot -> relay -> laptop link: robot topics come through the glide_link relay,
# live_source republishes them on the laptop's ROS graph, and the link viewer shows two
# windows:
#   1. images:  forward camera + sittability heatmap | planner preview (navfn, as row 1
#                 right of stream_demo.sh: cost-to-goal, path, heading, angular.z;
#                 nothing published)
#               raw forward camera | raw /local_costmap/costmap (robot at the /odom pose)
#   2. statistics: per-topic rates (robot / link / laptop Hz, kB/s, latency, drops) |
#               odom, costmap, camera_info, tf (camera pose vs the BEV's CAM_IN_BASE), link
#
#   ./demos/link_demo.sh                       # simulated robot (default bag below)
#   ./demos/link_demo.sh --sim BAG [replay options, e.g. --rate 2 or --synthetic-costmap]
#   ./demos/link_demo.sh --robot [HOST]        # the real Glide; HOST defaults to $GLIDE_HOST
#                                              # or 10.42.0.45. Start the relay first:
#                                              #   ./glide_robot.sh deploy && ./glide_robot.sh start
#   LIVE_ARGS="--max-rate /camera_up/depth/image_raw=3" ./demos/link_demo.sh   # live_source options
#   VIEWER_ARGS="--headless --duration 30 --snapshot data/plots/link_demo.png" ./demos/link_demo.sh
#   NAVFN=0 ./demos/link_demo.sh               # without the model/planner row (figure 1 row 1)
#   VIEWER_ARGS="--max-planner-reset-delay-frames 10" ./demos/link_demo.sh   # planner hold
#                                              # after the goal is lost (default 20 updates)
#   AFFORDANCE_CKPT=data/runs/<run>/best.pt ./demos/link_demo.sh   # model for that row
#                                              # (default: newest data/runs/*/best.pt)
#
# Simulation stands in for the robot exactly: the bag replay (cameras, camera_info, /odom,
# the recorded costmap, /tf, /tf_static) and the real robot/glide_link_relay.py run on ROS
# domain 33 like the robot's stack, and the relay listens on localhost:$LINK_PORT (8770).
# live_source and the viewer run on domain ${ROS_DOMAIN_ID:-0}, as on the laptop. Only the
# network is missing: everything goes over loopback, so rates and latency here are the
# best case; the robot's Wi-Fi will be slower.
#
# Nothing here publishes /cmd_vel; it can't move the robot. Close both windows to stop.
# --snapshot X.png saves X.png (images) and X_stats.png (statistics).
# The statistics window's Start / Pause / Stop buttons record the images window to
# data/plots/recordings/link_<date>_<time>.mp4 (H.264, composed off-screen at the panels'
# own rates; VIEWER_ARGS="--record-fps 15 --record-width 1920").
set -euo pipefail
cd "$(dirname "$0")/.."
source env/activate_ros.sh

MODE=sim
BAG=data/bags/rosbag2_alpha_033_2026-11-25_23-29-23     # nav-mode bag: odom, costmap, tf
HOST="${GLIDE_HOST:-10.42.0.45}"
PORT="${LINK_PORT:-8770}"
case "${1:-}" in
    --robot) MODE=robot; shift; [[ $# -gt 0 && "$1" != -* ]] && { HOST="$1"; shift; } ;;
    --sim) shift; [[ $# -gt 0 && "$1" != -* ]] && { BAG="$1"; shift; } ;;
    "") ;;
    *) echo "usage: $0 [--sim BAG [replay options] | --robot [HOST]]" >&2; exit 2 ;;
esac
LAPTOP_DOMAIN="$ROS_DOMAIN_ID"
ROBOT_DOMAIN=33

PIDS=()
cleanup() {
    for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
    for p in "${PIDS[@]}"; do wait "$p" 2>/dev/null || true; done
}
trap cleanup EXIT

if [[ $MODE == sim ]]; then
    [[ -e "$BAG" ]] || { echo "no bag at $BAG" >&2; exit 1; }
    [[ "$LAPTOP_DOMAIN" != "$ROBOT_DOMAIN" ]] || { echo "ROS_DOMAIN_ID must not be $ROBOT_DOMAIN" >&2; exit 1; }
    if (echo > "/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
        echo "port $PORT is already in use (another relay or tunnel?); set LINK_PORT" >&2; exit 1
    fi
    HOST=localhost
    mkdir -p data/logs
    echo "simulated robot: $(basename "$BAG") on domain $ROBOT_DOMAIN, relay on localhost:$PORT" \
         "(logs: data/logs/link_demo_{replay,relay}.log)"
    ROS_DOMAIN_ID=$ROBOT_DOMAIN python -m glide_bridge.ros.replay "$BAG" --loop \
        --streams up_color up_depth --extra-topics /tf /tf_static "$@" \
        > data/logs/link_demo_replay.log 2>&1 &
    PIDS+=($!)
    ROS_DOMAIN_ID=$ROBOT_DOMAIN python robot/glide_link_relay.py --port "$PORT" \
        > data/logs/link_demo_relay.log 2>&1 &
    PIDS+=($!)
    sleep 2
fi

echo "laptop side on domain $LAPTOP_DOMAIN: live_source <- $HOST:$PORT"
# shellcheck disable=SC2086
python -m glide_bridge.ros.live_source --host "$HOST" --port "$PORT" ${LIVE_ARGS:-} &
PIDS+=($!)
NAV_ARGS=()
[[ "${NAVFN:-1}" != 0 ]] && NAV_ARGS=(--navfn ${AFFORDANCE_CKPT:+"$AFFORDANCE_CKPT"})
# shellcheck disable=SC2086
python -m glide_bridge.ros.link_viewer ${NAV_ARGS[@]+"${NAV_ARGS[@]}"} ${VIEWER_ARGS:-}
