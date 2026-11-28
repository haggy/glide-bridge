#!/usr/bin/env python3
"""Check a pulled Glide bag: finalized, and has the topics a nav-mode session needs.

Prints, per ``.mcap`` part, whether it was closed properly (ends with the MCAP magic),
then one line per expected topic with its message count and average rate over the
bag, and a PASS/FAIL summary. Topics in the bag but not on the list are shown too.

The expected list is the nav-mode recording (``robot/make_nav_config.py``): the four
``_rfps`` camera streams, the local costmap, ``/cmd_vel``, TF, odometry, IMU and GPS.

Examples
--------
::

    uv run python demos/check_bag.py data/bags/rosbag2_alpha_033_2026-11-28_...
    uv run python demos/check_bag.py                 # newest bag in data/bags/
    uv run python demos/check_bag.py BAG --dc        # plain data-collection bag (no costmap)

Notes
-----
Counts and the time span come from the MCAP summary (instant). A part that was never
finalized has no summary, so it is read front to back up to where it breaks; its
counts then cover only the readable part. Rate = count / bag duration, in Hz.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from mcap.reader import make_reader
from mcap.records import Channel, Message
from mcap.stream_reader import StreamReader

MCAP_MAGIC: bytes = b"\x89MCAP0\r\n"

CAMERA_TOPICS: tuple[str, ...] = (
    "/camera_up/color/image_raw_rfps", "/camera_up/depth/image_raw_rfps",
    "/camera_down/color/image_raw_rfps", "/camera_down/depth/image_raw_rfps",
)
BASE_TOPICS: tuple[str, ...] = CAMERA_TOPICS + ("/odom", "/imu", "/gps/fix")
NAV_TOPICS: tuple[str, ...] = ("/local_costmap/costmap", "/tf", "/tf_static")
# Recorded in nav mode but legitimately empty: /cmd_vel only carries messages while Nav2 has a
# goal (goals_orchestrator is off), and Glidance's costmap publishes full maps, not updates.
NAV_MAY_BE_EMPTY: tuple[str, ...] = ("/cmd_vel", "/local_costmap/costmap_updates")


def is_finalized(f: Path) -> bool:
    """Whether ``f`` ends with the MCAP magic, i.e. the recorder closed it."""
    with open(f, "rb") as fh:
        fh.seek(0, 2)
        if fh.tell() < 2 * len(MCAP_MAGIC):
            return False
        fh.seek(-len(MCAP_MAGIC), 2)
        return fh.read() == MCAP_MAGIC


def count_part(f: Path) -> tuple[dict[str, int], int | None, int | None, bool]:
    """Message counts and time span of one ``.mcap`` part.

    Returns
    -------
    tuple
        (topic -> count, first log time ns or None, last log time ns or None,
        finalized).
    """
    counts: dict[str, int] = {}
    if is_finalized(f):
        with open(f, "rb") as fh:
            summary = make_reader(fh).get_summary()
        if summary is not None and summary.statistics is not None:
            st = summary.statistics
            for cid, chan in summary.channels.items():
                counts[chan.topic] = counts.get(chan.topic, 0) + st.channel_message_counts.get(cid, 0)
            return counts, st.message_start_time, st.message_end_time, True
    # Unfinalized (or no statistics): stream until the file breaks.
    channels: dict[int, str] = {}
    t0: int | None = None
    t1: int | None = None
    with open(f, "rb") as fh:
        try:
            for rec in StreamReader(fh).records:
                if isinstance(rec, Channel):
                    channels[rec.id] = rec.topic
                elif isinstance(rec, Message):
                    topic = channels.get(rec.channel_id, "?")
                    counts[topic] = counts.get(topic, 0) + 1
                    t0 = rec.log_time if t0 is None else min(t0, rec.log_time)
                    t1 = rec.log_time if t1 is None else max(t1, rec.log_time)
        except Exception:  # damaged tail of an unfinished recording
            pass
    return counts, t0, t1, False


def newest_bag(root: Path) -> Path:
    """Most recently modified bag folder under ``root``."""
    bags = [p for p in root.iterdir() if p.is_dir() and any(p.glob("*.mcap"))]
    if not bags:
        raise SystemExit(f"no bags in {root}")
    return max(bags, key=lambda p: p.stat().st_mtime)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``python demos/check_bag.py [BAG] [--dc]``."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bag", nargs="?", help="bag folder or .mcap file (default: newest in data/bags/)")
    p.add_argument("--dc", action="store_true", help="plain data-collection bag: don't require the nav topics")
    p.add_argument("--require", nargs="*", default=[], help="extra topics that must be present")
    args = p.parse_args(argv)

    bag = Path(args.bag) if args.bag else newest_bag(Path(__file__).resolve().parent.parent / "data" / "bags")
    parts = sorted(bag.glob("*.mcap")) if bag.is_dir() else [bag]
    if not parts:
        print(f"no .mcap files in {bag}")
        return 1

    print(f"bag: {bag}")
    counts: dict[str, int] = {}
    t0s: list[int] = []
    t1s: list[int] = []
    all_final = True
    for f in parts:
        c, t0, t1, final = count_part(f)
        all_final &= final
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
        if t0 is not None and t1 is not None:
            t0s.append(t0)
            t1s.append(t1)
        size = f.stat().st_size / 1e6
        print(f"  {f.name}  {size:7.1f} MB  {'finalized' if final else 'NOT FINALIZED (counts cover the readable part)'}")
    dur = (max(t1s) - min(t0s)) / 1e9 if t0s else 0.0
    print(f"  duration {dur:.1f} s\n")

    expected = list(BASE_TOPICS) + ([] if args.dc else list(NAV_TOPICS)) + list(args.require)
    missing = []
    print(f"  {'count':>7}  {'Hz':>6}  topic")
    for t in expected:
        n = counts.get(t, 0)
        hz = n / dur if dur > 0 else 0.0
        flag = "" if n else "   <-- MISSING"
        if not n:
            missing.append(t)
        print(f"  {n:7d}  {hz:6.2f}  {t}{flag}")
    if not args.dc:
        for t in NAV_MAY_BE_EMPTY:
            n = counts.get(t, 0)
            note = "" if n else "   (empty is normal: no Nav2 goal / full maps only)"
            print(f"  {n:7d}  {n / dur if dur > 0 else 0:6.2f}  {t}{note}")
        expected += list(NAV_MAY_BE_EMPTY)
    others = sorted(t for t in counts if t not in expected)
    if others:
        print("\n  also recorded:")
        for t in others:
            print(f"  {counts[t]:7d}  {counts[t] / dur if dur > 0 else 0:6.2f}  {t}")

    up, down = counts.get(CAMERA_TOPICS[0], 0), counts.get(CAMERA_TOPICS[2], 0)
    if up and down and min(up, down) < 0.7 * max(up, down):
        print(f"\n  note: up color {up} vs down color {down} frames; the up camera drops frames "
              "when its depth stamps lag color (see CLAUDE.md)")

    ok = all_final and not missing
    print(f"\n{'PASS' if ok else 'FAIL'}: "
          + ("all parts finalized" if all_final else "unfinalized part(s)")
          + (", all expected topics present" if not missing else f", missing {', '.join(missing)}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
