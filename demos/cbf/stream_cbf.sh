#!/usr/bin/env bash
# Stream a bag through the CBF-RRT planner (src/planner_cbf) and watch it live:
#   top left:    up color + predicted sittability heatmap (walking speed from /odom)
#   right:       costmap with seat cells (cyan), goal region (green), h = 0 (red dashed),
#                the CBF-RRT tree (gray), chosen branch (orange), path spline (blue; red
#                where it dips below h = 0), robot (red) and lookahead point (blue dot)
#   bottom left: yaw rate before / after the safety filter, clearance h at the robot and
#                along the spline, last 30 s
# The safety filter is the No-Op placeholder until the speed-independent CBF exists.
# Nothing is published: the yaw rate is what the planner would send as angular.z.
#
#   ./demos/cbf/stream_cbf.sh                                   # classroom bag (11-25 23-29)
#   ./demos/cbf/stream_cbf.sh data/bags/rosbag2_alpha_033_2026-11-25_23-26-22
#   ./demos/cbf/stream_cbf.sh BAG --rate 0.5                    # extra args go to the replay
#   VIEWER_ARGS="--view 3 --reach 0.6" ./demos/cbf/stream_cbf.sh BAG   # args for the viewer
#   VIEWER_ARGS="--record data/plots/cbf_stream.mp4" ./demos/cbf/stream_cbf.sh BAG
#
# Costmap: bags with a data/synthetic/<bag> folder replay the synthetic costmap (the
# recorded ones are ~95% unknown, RB-9); COSTMAP=recorded uses the bag's own. Bags without
# /odom (before 11-21) can't plan: the figure says what it is waiting for.
# Model: newest data/runs/*/best.pt unless AFFORDANCE_CKPT=path/best.pt.
# Close the window to stop (the replay is stopped with it).
set -euo pipefail
cd "$(dirname "$0")/../.."
source env/activate_ros.sh

BAG="${1:-data/bags/rosbag2_alpha_033_2026-11-25_23-29-23}"
shift || true
NAME="$(basename "${BAG%/}")"
[[ "$NAME" == *.mcap ]] && NAME="$(basename "$(dirname "$BAG")")"   # one part -> its recording
REPLAY_ARGS=(--loop --streams up_color up_depth)
if [[ "${COSTMAP:-synthetic}" != recorded && -d "data/synthetic/$NAME" ]]; then
    REPLAY_ARGS+=(--synthetic-costmap "data/synthetic/$NAME")
    echo "costmap: synthetic (data/synthetic/$NAME)"
else
    echo "costmap: as recorded"
fi
# shellcheck disable=SC2206
V_ARGS=(${VIEWER_ARGS:-})
[[ -n "${AFFORDANCE_CKPT:-}" ]] && V_ARGS+=(--affordance "$AFFORDANCE_CKPT")

python -m glide_bridge.ros.replay "$BAG" "${REPLAY_ARGS[@]}" "$@" &
REPLAY=$!
trap 'kill $REPLAY 2>/dev/null; wait $REPLAY 2>/dev/null' EXIT
python -m glide_bridge.ros.cbf_viewer ${V_ARGS[@]+"${V_ARGS[@]}"}
