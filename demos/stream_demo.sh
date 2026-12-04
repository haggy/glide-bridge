#!/usr/bin/env bash
# Replay a bag onto the Glide topics and watch them in a matplotlib window:
#   row 1: up color + predicted sittability heatmap | navigation field toward the hot
#          cells (src.nav.navfn): cost-to-goal, downhill arrows, lookahead path +
#          desired heading (blue), and the angular.z it would send (nothing is published)
#   row 2: forward (up) color, raw | the heatmap's bird's-eye view (from up depth)
#   row 3: /local_costmap/costmap | the same costmap with the BEV's hot cells (cyan),
#          both with the robot at the /odom pose (src.model.bev.bev2costmap)
# Each panel updates at its own topic's rate. Depth is replayed (the BEV needs it) but
# not shown.
#
#   ./demos/stream_demo.sh data/bags/rosbag2_alpha_033_2026-11-25_23-29-23
#   ./demos/stream_demo.sh BAG --synthetic-costmap   # data/synthetic/<bag> costmap instead
#   ./demos/stream_demo.sh                      # synthetic bag (up 6 fps, down 2 fps), made on first run
#   ./demos/stream_demo.sh BAG --rate 6                         # 6x speed
#   ./demos/stream_demo.sh BAG --streams up_color down_color    # color only (both nodes)
#
# The costmap row needs /odom and /local_costmap/costmap: the 11-25 nav bags have both,
# but their recorded costmaps are ~95% unknown (RB-9), so --synthetic-costmap (bags with
# a data/synthetic/<bag> folder) shows more. Bags without them leave the row waiting.
#
# Model checkpoint: newest data/runs/*/best.pt; pick one with AFFORDANCE_CKPT=path/best.pt,
# or AFFORDANCE=0 for the YOLO detection row instead (no heatmap, costmap or navfn panels;
# row 1 is then up color | down color).
#
# Close the window to stop. A timing report is saved to data/plots/stream_timing.png.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/activate_ros.sh

BAG="${1:-data/bags/synthetic}"
shift || true
if [[ "$BAG" == data/bags/synthetic && ! -e "$BAG" ]]; then
    python demos/make_synthetic_bag.py "$BAG" --fps 6 --seconds 30
fi

# --streams applies to both nodes (what gets published and which panels to show);
# every other extra argument goes to the replay.
STREAMS=()
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    if [[ "${args[i]}" == --streams ]]; then
        while ((i + 1 < ${#args[@]})) && [[ "${args[i + 1]}" != -* ]]; do
            STREAMS+=("${args[i + 1]}"); ((i += 1))
        done
    fi
done
# The viewer shows color only unless --streams says otherwise; the replay still sends
# its default streams (color + depth) for the BEV.
# With the affordance rows, the navfn panel takes the down color panel's place and the
# heatmap swaps with the raw color panel (heatmap on top).
if [[ "${AFFORDANCE:-1}" != 0 ]]; then
    VIEWER_ARGS=(--streams up_color)
else
    VIEWER_ARGS=(--streams up_color down_color)
fi
((${#STREAMS[@]})) && VIEWER_ARGS=(--streams "${STREAMS[@]}")
if [[ "${AFFORDANCE:-1}" != 0 ]]; then
    VIEWER_ARGS+=(--affordance ${AFFORDANCE_CKPT:+"$AFFORDANCE_CKPT"} --costmap --navfn
                  --heatmap-top)
fi

python -m glide_bridge.ros.replay "$BAG" --loop "$@" &
REPLAY=$!
trap 'kill $REPLAY 2>/dev/null; wait $REPLAY 2>/dev/null' EXIT
python -m glide_bridge.ros.viewer --plot data/plots/stream_timing.png ${VIEWER_ARGS[@]+"${VIEWER_ARGS[@]}"}
