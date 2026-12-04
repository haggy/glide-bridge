"""Review sheets for one auto-label run: every box of a label, its mask and its fate.

For each recording in a run, draws the frames that have a box of ``--label`` (default
"bench") in a grid: mask filled, box outlined green if training keeps it and red if
:func:`src.model.dataset.split_seats` ignores it, with the combined score
``(p_sit + YOLO conf) / 2`` and the YOLO confidence printed on the box. Frames that
failed Qwen's gate (no boxes at all) are listed in the title, so missed seats can be
spotted on the bag's contact sheet.

Examples
--------
::

    uv run python -m demos.label_review bag_1126_up                 # benches
    uv run python -m demos.label_review bag_1126_up --label chair --recording 03-56-45
    # -> data/plots/label_review/<run>_<label>_<recording>.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.model.dataset import (COMBINED_MIN, SOURCES, FrameLabel, LabelSource,  # noqa: E402
                               combined_score, load_labels, split_seats)

OUT_DIR: Path = Path("data/plots/label_review")
KEEP_RGB: tuple[float, float, float] = (0.1, 0.85, 0.1)
IGNORE_RGB: tuple[float, float, float] = (0.95, 0.15, 0.15)
MASK_RGB: np.ndarray = np.array([0, 220, 255], dtype=np.float32)


def find_source(run: str) -> LabelSource:
    """The :data:`SOURCES` entry whose label folder is named ``run``."""
    for s in SOURCES:
        if s.labels_dir.name == run:
            return s
    raise SystemExit(f"no run {run!r} in dataset.SOURCES: "
                     f"{[s.labels_dir.name for s in SOURCES]}")


def overlay(label: FrameLabel, keep_label: str) -> np.ndarray:
    """Frame with the masks of every ``keep_label`` box blended in (40 % cyan).

    Returns
    -------
    np.ndarray
        (H, W, 3) uint8 RGB.
    """
    assert label.source is not None
    img: np.ndarray = np.asarray(Image.open(label.source.frames_dir / label.image)
                                 .convert("RGB")).astype(np.float32)  # (H, W, 3)
    stem = Path(label.image).stem
    for s in label.seats:
        if s.label != keep_label:
            continue
        mpath = label.source.labels_dir / "masks" / f"{stem}_{s.index}.png"
        if mpath.exists():
            m: np.ndarray = np.asarray(Image.open(mpath)) > 0     # (H, W) bool
            img[m] = 0.6 * img[m] + 0.4 * MASK_RGB
    return img.clip(0, 255).astype(np.uint8)


def draw_recording(labels: list[FrameLabel], label: str, out: Path, cols: int = 6,
                   max_frames: int = 60) -> tuple[int, int]:
    """One review sheet for one recording; returns (boxes kept, boxes total).

    Parameters
    ----------
    labels : list of FrameLabel
        All frames of the recording, in time order.
    label : str
        Box label to review.
    out : Path
        PNG to write.
    cols, max_frames : int
        Grid width; frames beyond ``max_frames`` are subsampled evenly.
    """
    rows_with = [lab for lab in labels if any(s.label == label for s in lab.seats)]
    n_kept = n_all = 0
    for lab in rows_with:
        kept_idx = {s.index for s in split_seats(lab).seats}
        for s in lab.seats:
            if s.label == label:
                n_all += 1
                n_kept += s.index in kept_idx
    if not rows_with:
        return 0, 0
    show = rows_with
    if len(show) > max_frames:
        pick = np.linspace(0, len(show) - 1, max_frames).round().astype(int)
        show = [show[i] for i in pick]
    rows = math.ceil(len(show) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.0), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, lab in zip(axes.flat, show):
        kept_idx = {s.index for s in split_seats(lab).seats}
        ax.imshow(overlay(lab, label))
        for s in lab.seats:
            if s.label != label:
                continue
            x1, y1, x2, y2 = s.box
            ok = s.index in kept_idx
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.5,
                                       ec=KEEP_RGB if ok else IGNORE_RGB))
            ax.text(x1 + 3, y1 + 14, f"{combined_score(lab, s):.2f} y{s.yolo_conf:.2f}",
                    fontsize=6, color="white",
                    bbox=dict(fc=KEEP_RGB if ok else IGNORE_RGB, ec="none", pad=1))
        ax.set_title(f"t{lab.t:g}  p_sit {lab.p_sit:.2f}", fontsize=7)
    gated = [lab for lab in labels if not lab.seats]
    rec = labels[0].recording
    fig.suptitle(f"{rec}: '{label}' boxes, kept {n_kept}/{n_all} (green: kept, red: "
                 f"ignored; label = combined score (dataset.combined_score) >= {COMBINED_MIN} to keep, y = YOLO "
                 f"conf)\n{len(rows_with)} frames with '{label}' (showing {len(show)}), "
                 f"{len(gated)} of {len(labels)} frames have no boxes at all",
                 fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return n_kept, n_all


def main() -> None:
    """Write one review sheet per recording of the run."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="label run folder name, e.g. bag_1126_up")
    ap.add_argument("--label", default="bench")
    ap.add_argument("--recording", default="", help="substring of the recordings to draw")
    ap.add_argument("--max-frames", type=int, default=60)
    args = ap.parse_args()
    labels = load_labels(find_source(args.run))
    by_rec: dict[str, list[FrameLabel]] = {}
    for lab in sorted(labels, key=lambda lb: (lb.recording, lb.t)):
        if args.recording in lab.recording:
            by_rec.setdefault(lab.recording, []).append(lab)
    for rec, labs in by_rec.items():
        out = OUT_DIR / f"{args.run}_{args.label}_{rec[-19:]}.png"
        kept, total = draw_recording(labs, args.label, out, max_frames=args.max_frames)
        if total:
            print(f"{rec}: kept {kept}/{total} '{args.label}' boxes -> {out}")


if __name__ == "__main__":
    main()
