#!/bin/bash
# Laptop-side helper for the Glide robot (Glidance alpha 2) over SSH.
#
#   ./glide_robot.sh deploy           copy the relay to /data/glide_link on the robot
#   ./glide_robot.sh start | stop | status | log
#                                     run the relay in the background (port 8770)
#   ./glide_robot.sh info             active config, service states, disk space
#   ./glide_robot.sh uploader stop|start|status
#                                     Glidance's cloud bag uploader
#   ./glide_robot.sh bag start|stop   on-robot bag recording (data-collection mode only)
#   ./glide_robot.sh nav config | start [--diff] | stop | status | log
#                                     data-collection mode + Glidance's local costmap:
#                                     config builds /data/glide_link/glide_alpha2_dc_nav.yaml
#                                     (and the _diff variant) on the robot
#                                     (robot/make_nav_config.py); start stops
#                                     glide_launch.service and launches that config instead;
#                                     --diff launches it without Glidance's motor-board driver
#                                     (for `diff start`); stop ends it (and diff_drive) but
#                                     does NOT restart glide_launch.service (start that by
#                                     hand if wanted). Nav2 gets no goals (goals_orchestrator
#                                     off), so only the costmap runs.
#   ./glide_robot.sh nav cleanup [--dry-run]
#                                     kill ROS nodes orphaned by a nav launch that died (they
#                                     keep using CPU and would run twice after the next start);
#                                     nav stop does this too. Glidance's service is untouched.
#   ./glide_robot.sh bags             list bags in /data
#   ./glide_robot.sh pull-bags [N] [DEST]
#                                     copy the N newest finished bags (default 1) to DEST
#                                     (default ./data/bags)
#   ./glide_robot.sh pull-bag NAME [DEST]
#                                     copy one bag by name, e.g. rosbag2_alpha_033_2026-11-25_22-59-16
#   ./glide_robot.sh diff start [--armed] [OPTS] | stop | status | log | wheel-test [OPTS]
#                                     differential steering (robot/diff_drive.py): Twist on
#                                     /cmd_vel -> per-wheel drive levels over the motor-board
#                                     serial port. Needs `nav start --diff`. Shadow mode (no
#                                     output) unless --armed. wheel-test DRIVES each S14
#                                     field alone (level 4, 1.5 s) and reports which wheel
#                                     moved (--swap-wheels if swapped).
#   ./glide_robot.sh teleop [OPTS]    keyboard -> Twist on /cmd_vel (robot/teleop_twist.py):
#                                     standard: Up release brake, Left/Right steer, q quit;
#                                     --mode differential: Up/Down assist speed, Left/Right
#                                     yaw rate. Kickstand first. OPTS: --help lists them
#   ./glide_robot.sh ssh              interactive shell on the robot
#
# Run deploy again after changing anything in robot/.
#
# Robot address: GLIDE_HOST (default 10.42.0.45, room 209 hotspot; room 506 is
# 192.168.0.184). SSH connections are shared for 10 minutes, so a password is
# asked for at most once. Use ssh-copy-id root@$GLIDE_HOST to skip it entirely.
set -euo pipefail

HOST=${GLIDE_HOST:-10.42.0.45}
DEST_DIR=/data/glide_link
NAV_CFG=$DEST_DIR/glide_alpha2_dc_nav.yaml
NAV_DIFF_CFG=$DEST_DIR/glide_alpha2_dc_nav_diff.yaml
# pgrep/pkill -f match the whole command line, and the remote `sh -c '...'` that ssh runs
# contains the search text itself, so a plain pattern always finds that shell and reports
# "running". Anchor on the interpreter instead: the real processes start with python3
# (ros2 is `#!/usr/bin/env python3`; run_relay.sh execs /usr/bin/python3), the shell never does.
NAV_PAT="^[^ ]*python[0-9.]* [^ ]*ros2 launch .*config:=$DEST_DIR/glide_alpha2_dc_nav(_diff)?[.]yaml"
NAV_DIFF_PAT="^[^ ]*python[0-9.]* [^ ]*ros2 launch .*config:=$NAV_DIFF_CFG"
RELAY_PAT='^[^ ]*python[0-9.]* [^ ]*glide_link_relay[.]py'
# ( -[^ ]+)*: interpreter flags such as -u come before the script path.
DIFF_PAT='^[^ ]*python[0-9.]*( -[^ ]+)* [^ ]*diff_drive[.]py'
# Anchored on the executable path (like the patterns above): an unanchored name would
# match the remote shell running this check, whose command line contains it.
MOTOR_PAT='^/shared/alpha20_motorboard_driver/lib/[^ ]*alpha20_motorboard_driver_node'
# Stop diff_drive.py: SIGINT makes it send neutral (S14 -0 0) three times before exiting.
DIFF_STOP_SH="if pkill -INT -f '$DIFF_PAT'; then
  for i in \$(seq 10); do pgrep -f '$DIFF_PAT' >/dev/null || break; sleep 0.5; done
  if pgrep -f '$DIFF_PAT' >/dev/null; then echo 'diff_drive still running; sending TERM'; pkill -TERM -f '$DIFF_PAT'; sleep 2; fi
  tail -n 1 $DEST_DIR/diff.log
else echo 'diff_drive not running'; fi"
# Remote script for `nav cleanup` (and the end of `nav stop`): kill ROS processes left behind
# when a nav launch dies without stopping its children (they keep running, reparented to
# init, and a new launch would run a second copy of every node). Glidance's own stack runs
# under glide_launch.service, i.e. in system.slice; anything started over SSH, including
# our launch and its orphans, is in user.slice. So: user.slice processes whose command
# line has --ros-args or a /shared/ path, minus the relay and the ros2 CLI daemon. This
# also catches nodes started by hand over SSH (ros2 run ...). Expects NAV_PAT and DRY.
ORPHAN_SH='
if pgrep -f "$NAV_PAT" >/dev/null; then
  echo "nav launch is running; its nodes are not orphans. Use: nav stop"; exit 1
fi
list_orphans() {
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    [ "$p" = "$$" ] && continue
    grep -q user.slice "$d/cgroup" 2>/dev/null || continue
    cmd=$(tr "\0" " " < "$d/cmdline" 2>/dev/null)
    case "$cmd" in
      ""|*glide_link_relay*|*ros2cli.daemon*) ;;
      *--ros-args*|/shared/*|*" /shared/"*) echo "$p $cmd" ;;
    esac
  done
}
orphans=$(list_orphans)
if [ -z "$orphans" ]; then echo "no orphaned ROS processes"; exit 0; fi
echo "$orphans" | cut -c1-120
n=$(echo "$orphans" | wc -l)
if [ "$DRY" = 1 ]; then echo "$n orphaned process(es); dry run, nothing killed"; exit 0; fi
pids=$(echo "$orphans" | cut -d" " -f1)
# Escalate gently. SIGINT is what ROS nodes treat as Ctrl-C: rclcpp shuts down and drivers
# close their serial ports. SIGKILL gives them no chance to, and a hardware driver killed
# mid-transfer can leave its board stuck until a hard power cycle (handle board, 2026-11-28).
alive=$pids
for step in INT:15 TERM:10; do
  sig=${step%:*}; secs=${step#*:}
  kill -$sig $alive 2>/dev/null
  for i in $(seq $secs); do
    left=""; for p in $alive; do [ -d /proc/$p ] && left="$left $p"; done
    alive=$left; [ -z "$alive" ] && break; sleep 1
  done
  [ -z "$alive" ] && break
  echo "still running after SIG$sig + ${secs} s:$alive"
done
if [ -n "$alive" ]; then
  for p in $alive; do
    c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
    case "$c" in *board_driver*|*motorboard*|*handleboard*)
      echo "WARNING: SIGKILL on a hardware driver ($p ${c%% *}); if its board stops responding"
      echo "         (e.g. the record button does nothing), power-cycle the robot (soft reboot may hang)." ;;
    esac
  done
  echo "sending KILL:$alive"; kill -KILL $alive 2>/dev/null
fi
echo "stopped $n orphaned process(es)"
'
HERE=$(cd "$(dirname "$0")" && pwd)
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/glide-%r@%h:%p" -o ControlPersist=10m
          -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new)
# Open the shared connection as its own detached process first. If the first `ssh` of a
# run became the master instead, it would keep this script's stdout/stderr open for the
# 10 min ControlPersist, so `./glide_robot.sh ... | tail` or `$(...)` would hang. Password
# prompts go to /dev/tty, so this still works interactively; on failure, the R call below
# reports the real error.
master() {
  ssh "${SSH_OPTS[@]}" -O check "root@$HOST" >/dev/null 2>&1 ||
    ssh "${SSH_OPTS[@]}" -o ControlMaster=yes -fN "root@$HOST" </dev/null >/dev/null 2>&1 || true
}
R() { master; ssh "${SSH_OPTS[@]}" "root@$HOST" "$@"; }
ROSENV='set +u; source /usr/bin/ros_setup.bash; cd /shared; source /shared/setup.bash;
export ROS_DOMAIN_ID=33 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file:///etc/cyclonedds/localhost_config.xml;'

cmd=${1:-help}; shift || true
case "$cmd" in
  deploy)
    R "mkdir -p $DEST_DIR"
    scp "${SSH_OPTS[@]}" -q "$HERE/robot/glide_link_relay.py" "$HERE/robot/run_relay.sh" \
        "$HERE/robot/make_nav_config.py" "$HERE/robot/teleop_twist.py" "$HERE/robot/diff_drive.py" \
        "root@$HOST:$DEST_DIR/"
    R "chmod +x $DEST_DIR/*.sh $DEST_DIR/*.py && ls -l $DEST_DIR"
    ;;
  start)
    R "pgrep -f '$RELAY_PAT' >/dev/null && { echo 'relay already running'; exit 0; }
       # cd must not be chained to nohup with &&: the trailing & would then background the
       # whole list in a subshell that holds ssh's stdout until the relay exits.
       cd $DEST_DIR || exit 1
       nohup ./run_relay.sh $* > $DEST_DIR/relay.log 2>&1 < /dev/null &
       sleep 4; tail -n 5 $DEST_DIR/relay.log"
    echo "Relay: $HOST:8770"
    ;;
  stop)
    R "pkill -INT -f '$RELAY_PAT' && echo stopped || echo 'not running'"
    ;;
  status)
    R "pgrep -af '$RELAY_PAT' || echo 'relay not running'; tail -n 3 $DEST_DIR/relay.log 2>/dev/null || true"
    ;;
  log)
    R "tail -n ${1:-50} -f $DEST_DIR/relay.log"
    ;;
  info)
    R "echo -n 'boot config: '; grep -o 'config:=[^ ]*' /home/root/bringup.sh || true
       for s in glide_launch glidance-rosbag-uploader; do echo -n \"\$s: \"; systemctl is-active \$s.service || true; done
       df -h / /data | sed 1d
       echo -n 'relay: '; pgrep -f '$RELAY_PAT' >/dev/null && echo running || echo stopped
       echo -n 'dc+costmap launch: '; if pgrep -f '$NAV_DIFF_PAT' >/dev/null; then echo 'running (--diff)'; elif pgrep -f '$NAV_PAT' >/dev/null; then echo running; else echo stopped; fi
       echo -n 'diff_drive: '; pgrep -af '$DIFF_PAT' | grep -q -- --armed && echo ARMED || { pgrep -f '$DIFF_PAT' >/dev/null && echo shadow || echo stopped; }"
    ;;
  uploader)
    case "${1:-status}" in
      stop)   R "systemctl stop glidance-rosbag-uploader.service; systemctl is-active glidance-rosbag-uploader.service || true" ;;
      start)  R "systemctl start glidance-rosbag-uploader.service; systemctl is-active glidance-rosbag-uploader.service" ;;
      status) R "systemctl is-active glidance-rosbag-uploader.service || true" ;;
      *) echo "uploader stop|start|status"; exit 2 ;;
    esac
    ;;
  bag)
    case "${1:-}" in
      start) v=true ;; stop) v=false ;; *) echo "bag start|stop"; exit 2 ;;
    esac
    R "$ROSENV ros2 service call /bag_record std_srvs/srv/SetBool '{data: $v}'"
    ;;
  nav)
    case "${1:-status}" in
      config)
        R "python3 $DEST_DIR/make_nav_config.py --out $NAV_CFG &&
           python3 $DEST_DIR/make_nav_config.py --no-motorboard --out $NAV_DIFF_CFG"
        ;;
      start)
        cfg=$NAV_CFG; mb=""; label="dc+costmap"
        if [ "${2:-}" = --diff ]; then cfg=$NAV_DIFF_CFG; mb="--no-motorboard"; label="dc+costmap --diff (no motor-board driver)"; fi
        R "set -e
           [ -f $cfg ] || python3 $DEST_DIR/make_nav_config.py $mb --out $cfg
           if pgrep -f '$NAV_PAT' >/dev/null; then
             pgrep -af '$NAV_PAT' | grep -q -- 'config:=$cfg' && { echo '$label launch already running'; exit 0; }
             echo 'a nav launch with the other config is running; run: nav stop'; exit 1
           fi
           if [ -z '$mb' ] && pgrep -f '$DIFF_PAT' >/dev/null; then
             echo 'diff_drive.py owns the motor-board port; run: diff stop (or nav start --diff)'; exit 1
           fi
           systemctl stop glide_launch.service
           cd $DEST_DIR   # separate from nohup: see the relay start comment
           nohup bash -c '$ROSENV exec ros2 launch glide_launchers glide.launch.py rviz:=false config:=$cfg release:=true' > $DEST_DIR/nav.log 2>&1 < /dev/null &
           sleep 5; tail -n 5 $DEST_DIR/nav.log"
        echo "Launched $label. Nav2 starts after its launch delay; check with: $0 nav status"
        [ -n "$mb" ] && echo "Steering: $0 diff start (shadow) once the stack is up."
        ;;
      stop)
        R "$DIFF_STOP_SH" || true
        R "if pkill -INT -f '$NAV_PAT'; then
             for i in \$(seq 20); do pgrep -f '$NAV_PAT' >/dev/null || break; sleep 1; done
             pgrep -f '$NAV_PAT' >/dev/null && { echo 'still running after 20 s; sending TERM'; pkill -TERM -f '$NAV_PAT'; sleep 3; }
             echo 'dc+costmap launch stopped'
           else echo 'dc+costmap launch not running'; fi"
        # A launch killed with TERM (or one that died on its own) can leave nodes behind.
        R "NAV_PAT='$NAV_PAT'; DRY=0; $ORPHAN_SH" || true
        ;;
      cleanup)
        R "NAV_PAT='$NAV_PAT'; DRY=$([ "${2:-}" = --dry-run ] && echo 1 || echo 0); $ORPHAN_SH"
        ;;
      status)
        R "$ROSENV
           echo -n 'launch: '; if pgrep -f '$NAV_DIFF_PAT' >/dev/null; then echo 'running (--diff: no motor-board driver)'; elif pgrep -f '$NAV_PAT' >/dev/null; then echo running; else echo stopped; fi
           echo -n 'diff_drive: '; pgrep -f '$DIFF_PAT' >/dev/null && echo running || echo stopped
           echo -n 'glide_launch.service: '; systemctl is-active glide_launch.service || true
           # Processes, not ros2 node list: DDS discovery times out under load and printed
           # none of the costmap nodes while they were all running.
           echo '-- costmap processes:'; for n in controller_server lifecycle_manager ir_filter_node traversability_filter_node overhead_point_filter_node; do c=\$(pgrep -c -f \"^[^ ]*\$n \"); echo \"  \$n: \${c:-0}\"; done
           echo -n '-- load: '; cut -d' ' -f1-3 /proc/loadavg
           echo '-- /local_costmap/costmap rate:'; PYTHONUNBUFFERED=1 timeout 20 ros2 topic hz /local_costmap/costmap 2>&1 | grep -m1 average || echo '  no rate within 20 s. Under heavy load the ros2 CLI often fails to discover topics in time; a short test bag + demos/check_bag.py is the reliable check.'
           echo '-- TF map -> base_footprint (costmap global_frame is map):'; timeout 15 ros2 run tf2_ros tf2_echo map base_footprint 2>&1 | grep -m3 -E 'Translation|Rotation' || echo '  no transform in 15 s'"
        ;;
      log)
        R "tail -n ${2:-50} -f $DEST_DIR/nav.log"
        ;;
      *) echo "nav config|start [--diff]|stop|status|log|cleanup [--dry-run]"; exit 2 ;;
    esac
    ;;
  bags)
    R "cd /data && for d in \$(ls -dt rosbag2_* 2>/dev/null); do echo \"\$(du -sh \$d | cut -f1)  \$d\"; done"
    ;;
  pull-bags)
    n=${1:-1}; dest=${2:-$HERE/data/bags}; mkdir -p "$dest"
    # newest N directories that have metadata.yaml (written when a bag is closed)
    bags=$(R "cd /data && for d in \$(ls -dt rosbag2_* 2>/dev/null); do [ -f \$d/metadata.yaml ] && echo \$d; done | head -n $n")
    [ -z "$bags" ] && { echo "no finished bags in /data"; exit 1; }
    for b in $bags; do
      echo "pulling $b -> $dest/$b"
      R "tar -C /data -cf - $b" | tar -C "$dest" -xf -
      du -sh "$dest/$b"
    done
    ;;
  pull-bag)
    b=${1:?usage: pull-bag NAME [DEST]   (NAME as listed by: $0 bags)}
    b=${b#/data/}; b=${b%/}
    dest=${2:-$HERE/data/bags}; mkdir -p "$dest"
    case "$(R "[ -d /data/$b ] || echo missing; [ -f /data/$b/metadata.yaml ] || echo unfinished")" in
      *missing*) echo "no bag /data/$b on the robot (see $0 bags)"; exit 1 ;;
      *unfinished*) echo "warning: $b has no metadata.yaml (still recording, or cut off by a power loss);" \
                         "its last .mcap may be incomplete" ;;
    esac
    echo "pulling $b -> $dest/$b"
    R "tar -C /data -cf - $b" | tar -C "$dest" -xf -
    du -sh "$dest/$b"
    ;;
  diff)
    sub=${1:-status}; shift || true
    case "$sub" in
      start)
        armed=0; for a in "$@"; do [ "$a" = --armed ] && armed=1; done
        if [ $armed = 1 ]; then
          echo "ARMED differential drive: the wheel motors will be driven from /cmd_vel."
          echo "Glide on its kickstand first, someone at the power switch."
          echo "Stop with: $0 diff stop"
        fi
        args=""; for a in "$@"; do args+=" $(printf '%q' "$a")"; done
        R "[ -f $DEST_DIR/diff_drive.py ] || { echo 'not deployed: run ./glide_robot.sh deploy'; exit 1; }
           pgrep -f '$DIFF_PAT' >/dev/null && { echo 'diff_drive already running (diff stop first)'; exit 1; }
           [ \"\$(systemctl is-active glide_launch.service)\" = active ] && { echo 'glide_launch.service is active (its driver owns the board); use: nav start --diff'; exit 1; }
           pgrep -f '$MOTOR_PAT' >/dev/null && { echo \"Glidance's motor-board driver is running; use: nav stop, then nav start --diff\"; exit 1; }
           cd $DEST_DIR || exit 1
           nohup bash -c '$ROSENV exec nice -n -10 python3 -u $DEST_DIR/diff_drive.py$args' > $DEST_DIR/diff.log 2>&1 < /dev/null &
           sleep 4; grep -v multicast $DEST_DIR/diff.log | tail -n 4"
        ;;
      stop)
        R "$DIFF_STOP_SH"
        ;;
      status)
        R "pgrep -af '$DIFF_PAT' || echo 'diff_drive not running'
           echo -n 'motor-board driver (Glidance): '; pgrep -f '$MOTOR_PAT' >/dev/null && echo running || echo stopped
           grep -v multicast $DEST_DIR/diff.log 2>/dev/null | tail -n 3 || true"
        ;;
      log)
        R "tail -n ${1:-50} -f $DEST_DIR/diff.log"
        ;;
      wheel-test)
        master
        args=""; for a in "$@"; do args+=" $(printf '%q' "$a")"; done
        ssh -t "${SSH_OPTS[@]}" "root@$HOST" "
          pgrep -f '$DIFF_PAT' >/dev/null && { echo 'diff_drive is running: diff stop first'; exit 1; }
          pgrep -f '$MOTOR_PAT' >/dev/null && { echo \"Glidance's motor-board driver is running: nav stop, then nav start --diff\"; exit 1; }
          exec python3 -u $DEST_DIR/diff_drive.py --armed --wheel-test$args"
        ;;
      *) echo "diff start [--armed] [OPTS]|stop|status|log|wheel-test [OPTS]"; exit 2 ;;
    esac
    ;;
  teleop)
    # -t: the script reads arrow keys, so it needs a terminal on the robot side. Args are
    # passed through quoted for the remote shell.
    master
    args=""; for a in "$@"; do args+=" $(printf '%q' "$a")"; done
    ssh -t "${SSH_OPTS[@]}" "root@$HOST" "$ROSENV
      [ -f $DEST_DIR/teleop_twist.py ] || { echo 'not deployed: run ./glide_robot.sh deploy'; exit 1; }
      exec python3 $DEST_DIR/teleop_twist.py$args"
    ;;
  ssh)
    ssh "${SSH_OPTS[@]}" "root@$HOST"
    ;;
  *)
    sed -n '2,49p' "$0"; exit 2 ;;
esac
