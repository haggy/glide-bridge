"""Our sittability model vs. OOAL's ``sit_on`` affordance, scored on the same frames.

OOAL (Li et al., CVPR 2024, https://github.com/Reagan1311/OOAL) is the one-shot
affordance model tested before training our own (``model-tests/ooal``). This script:

1. picks an evaluation set of up-camera frames with their seat targets (as training
   builds them, :class:`src.model.dataset.SeatHeatmapDataset`);
2. runs OOAL on those frames in its own env (``model-tests/ooal/predict_frames.py``,
   cached as ``data/compare_ooal/<set>_ooal_<h>x<w>.npz``), once at upstream's 224x224
   and once at 336x588 (16:9, finer patch grid);
3. runs our checkpoint (default: the README's best) and scores all of them alike.

Writes ``data/plots/compare_ooal/<set>_metrics.{csv,md}`` and ``<set>_sheet.png``
(frame | target | ours | OOAL), and prints the table.

Sets: ``validation`` is the held-out recordings (``VAL_RECORDINGS``), unseen by both
models: the fair comparison. ``bench`` is the 11-26 bench bags; they are training data
of the 2026-12-03 model, so there it is an upper bound for ours.

Examples
--------
::

    uv run python -m demos.compare_ooal                       # validation and bench
    uv run python -m demos.compare_ooal --sets validation --ckpt data/runs/<run>/best.pt
    uv run python -m demos.compare_ooal --rerun-ooal          # recompute OOAL maps

Notes
-----
All scores use the pixels training scores (``valid``: inside the frame, outside boxes
the label checks ignored). ``target`` is the distance-transform heatmap of the seat
masks (1 at each object's core, 0 off seats).

- ``peak hit``: frames with a seat where ``target[argmax(pred)] > 0``, as in
  :func:`src.model.train.evaluate`. Scale-free: only where the maximum is matters.
- ``frame AUROC``: how well ``max(pred)`` separates frames with seats from frames
  without (0.5 = chance). Scale-free.
- ``pixel AP``: average precision of ``pred`` as a per-pixel seat detector against
  ``target > 0``, all frames pooled; scale-free up to ranking across frames.
- ``best IoU @ t``: ``max_t |pred > t & target > 0| / |pred > t | target > 0|``, the
  mask IoU at the threshold that suits that model best (an oracle threshold).
- ``warm IoU``: training's metric, ``pred > 0.5`` vs ``target > 0.5``. OOAL was never
  calibrated to this scale (its ``sit_on`` peaks were 0.6-0.8 on its own training
  images), so read the scale-free scores for OOAL.
- ``empty peak``: mean ``max(pred)`` on frames without seats (lower is better, but
  only comparable between models on the same scale).

OOAL maps are resized (bilinear) from the network input to the 640x360 frame, then
padded like the targets. AP and IoU come from 1000-bin histograms on [0, 1] (predictions
are clipped to it), so thresholds are resolved to 0.001.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.model.affordance import AffordGlide  # noqa: E402
from src.model.dataset import (FRAME_SIZE, VAL_RECORDINGS, FrameLabel,  # noqa: E402
                               SeatHeatmapDataset, load_sources, pad_to_stride)

REPO: Path = Path(__file__).resolve().parents[1]
OOAL_DIR: Path = REPO.parent / "model-tests" / "ooal"
CACHE_DIR: Path = REPO / "data" / "compare_ooal"
OUT_DIR: Path = REPO / "data" / "plots" / "compare_ooal"
OOAL_SIZES: tuple[tuple[int, int], ...] = ((224, 224), (336, 588))   # (h, w), px
BENCH_BAGS: tuple[str, ...] = ("2026-11-26_06-5", "2026-11-26_07-0")
BINS: int = 1000


@dataclass
class Scores:
    """Running sums for one model over one set (see the module Notes)."""

    name: str
    hits: int = 0
    seat_frames: int = 0
    inter: float = 0.0
    union: float = 0.0
    pos_hist: np.ndarray = field(default_factory=lambda: np.zeros(BINS, np.int64))
    neg_hist: np.ndarray = field(default_factory=lambda: np.zeros(BINS, np.int64))
    seat_peaks: list[float] = field(default_factory=list)
    empty_peaks: list[float] = field(default_factory=list)
    rec_hits: dict[str, list[int]] = field(default_factory=dict)   # rec -> [hits, frames]

    def add(self, pred: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor,
            rec: str) -> None:
        """Score one frame; all three are ``(H, W)`` on the same grid."""
        p: torch.Tensor = pred.masked_fill(~valid, float("-inf")).flatten()
        peak = float(p.max())
        has_obj = bool((tgt > 0).any())
        if has_obj:
            hit = bool(tgt.flatten()[p.argmax()] > 0)
            self.hits += hit
            self.seat_frames += 1
            r = self.rec_hits.setdefault(rec, [0, 0])
            r[0] += hit
            r[1] += 1
            self.seat_peaks.append(peak)
        else:
            self.empty_peaks.append(peak)
        w_p, w_t = (pred > 0.5) & valid, (tgt > 0.5) & valid
        self.inter += float((w_p & w_t).sum())
        self.union += float((w_p | w_t).sum())
        b: torch.Tensor = (pred.clamp(0, 1) * (BINS - 1)).round().long()
        on = (tgt > 0) & valid
        off = (tgt <= 0) & valid
        self.pos_hist += np.bincount(b[on].cpu().numpy(), minlength=BINS)
        self.neg_hist += np.bincount(b[off].cpu().numpy(), minlength=BINS)

    def summary(self) -> dict[str, float | str]:
        """Final metrics as a table row."""
        tp = np.cumsum(self.pos_hist[::-1])[::-1].astype(np.float64)   # pred >= bin
        fp = np.cumsum(self.neg_hist[::-1])[::-1].astype(np.float64)
        n_pos = float(self.pos_hist.sum())
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / max(n_pos, 1)
        rec_next = np.append(rec[1:], 0.0)        # recall at the next higher threshold
        ap = float(np.sum((rec - rec_next) * prec))
        iou = tp / np.maximum(n_pos + fp, 1)
        k = int(iou.argmax())
        return {"model": self.name,
                "peak_hit": self.hits / max(self.seat_frames, 1),
                "frame_auroc": auroc(self.seat_peaks, self.empty_peaks),
                "pixel_ap": ap,
                "best_iou": float(iou[k]), "best_iou_t": k / (BINS - 1),
                "warm_iou": self.inter / max(self.union, 1.0),
                "empty_peak": float(np.mean(self.empty_peaks)) if self.empty_peaks
                else float("nan"),
                "seat_peak": float(np.mean(self.seat_peaks)) if self.seat_peaks
                else float("nan")}


def auroc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Area under the ROC curve: P(a random ``pos`` score > a random ``neg`` one).

    Ties count one half (Mann-Whitney U / (n_pos n_neg)). NaN if either side is empty.
    """
    if not pos or not neg:
        return float("nan")
    a, b = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((a > b).sum() + 0.5 * (a == b).sum()) / (a.size * b.size))


def eval_set(name: str) -> list[FrameLabel]:
    """Up-camera frames of one evaluation set, in recording/time order."""
    kept, _ = load_sources(camera="up")
    if name == "validation":
        labs = [lab for lab in kept if lab.recording in VAL_RECORDINGS]
    elif name == "bench":
        labs = [lab for lab in kept if any(s in lab.recording for s in BENCH_BAGS)]
    else:
        raise ValueError(name)
    return sorted(labs, key=lambda lab: (lab.recording, lab.t))


def ooal_maps(set_name: str, labs: list[FrameLabel], size: tuple[int, int],
              rerun: bool) -> np.ndarray:
    """OOAL ``sit_on`` maps for ``labs``, from the cache or by running OOAL.

    Returns
    -------
    np.ndarray
        ``(N, h, w)`` float16, in the order of ``labs``.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lst = CACHE_DIR / f"{set_name}_frames.txt"
    paths = "\n".join(str(lab.source.frames_dir / lab.image) for lab in labs) + "\n"
    out = CACHE_DIR / f"{set_name}_ooal_{size[0]}x{size[1]}.npz"
    stale = not lst.exists() or lst.read_text() != paths
    if rerun or stale or not out.exists():
        lst.write_text(paths)
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        subprocess.run(["uv", "run", "python", "predict_frames.py", str(lst), str(out),
                        "--size", str(size[0]), str(size[1])],
                       cwd=OOAL_DIR, env=env, check=True)
    maps: np.ndarray = np.load(out)["maps"]
    if len(maps) != len(labs):
        raise RuntimeError(f"{out}: {len(maps)} maps for {len(labs)} frames; use --rerun-ooal")
    return maps


def to_target_grid(m: np.ndarray) -> torch.Tensor:
    """An OOAL map ``(h, w)`` -> the padded target grid (384x640), 0 in the padding."""
    t: torch.Tensor = torch.from_numpy(m.astype(np.float32))[None, None]
    t = F.interpolate(t, size=(FRAME_SIZE[1], FRAME_SIZE[0]), mode="bilinear",
                      align_corners=False)[0, 0]
    return pad_to_stride(t, 0.0)


def best_checkpoint() -> Path:
    """``data/runs/<run>/best.pt`` of the run the README names as best."""
    text = (REPO / "demos" / "README.md").read_text()
    m = re.search(r"^- \*\*Run:\*\* `([^`]+)`", text, re.M)
    if not m:
        raise SystemExit("no '- **Run:**' line in demos/README.md; pass --ckpt")
    return REPO / "data" / "runs" / m.group(1) / "best.pt"


def write_tables(set_name: str, rows: list[dict[str, float | str]], n_frames: int,
                 n_seat: int, rec_rows: list[str], note: str) -> str:
    """Write ``<set>_metrics.csv`` and ``.md``; return the Markdown."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{set_name}_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = [f"### {set_name}: {n_frames} frames, {n_seat} with seats, "
          f"{n_frames - n_seat} without", "", note, "",
          "| Model | Peak hit | Frame AUROC | Pixel AP | Best IoU (at t) | Warm IoU | "
          "Seat-frame peak | Empty-frame peak |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['model']} | {r['peak_hit']:.2f} | {r['frame_auroc']:.2f} | "
                  f"{r['pixel_ap']:.2f} | {r['best_iou']:.2f} ({r['best_iou_t']:.2f}) | "
                  f"{r['warm_iou']:.2f} | {r['seat_peak']:.2f} | {r['empty_peak']:.2f} |")
    md += ["", "Peak hit per recording:", ""] + rec_rows
    text = "\n".join(md) + "\n"
    (OUT_DIR / f"{set_name}_metrics.md").write_text(text)
    return text


def draw_sheet(set_name: str, ds: SeatHeatmapDataset, preds: dict[str, list[np.ndarray]],
               n_seat: int = 8, n_empty: int = 2) -> Path:
    """Frame | target | each model's map for a few seat frames and a few empty ones.

    All maps share the 0-1 color scale; one extra column shows the first OOAL map
    divided by its own maximum, to show where OOAL points even when it is faint.
    """
    seat = [i for i in range(len(ds)) if ds.targets[i].max() > 0]
    empty = [i for i in range(len(ds)) if ds.targets[i].max() <= 0]
    pick = [seat[j] for j in np.linspace(0, len(seat) - 1, min(n_seat, len(seat))).astype(int)]
    pick += [empty[j] for j in np.linspace(0, len(empty) - 1,
                                           min(n_empty, len(empty))).astype(int)] if empty else []
    names = list(preds)
    first_ooal = next(n for n in names if n.startswith("OOAL"))
    cols = 2 + len(names) + 1
    fig, axs = plt.subplots(len(pick), cols, figsize=(2.9 * cols, 1.75 * len(pick)),
                            squeeze=False, layout="constrained")
    for row, i in zip(axs, pick):
        img, tgt, valid = ds[i]
        rows_ = valid.any(1).nonzero().squeeze(1)
        cols_ = valid.any(0).nonzero().squeeze(1)
        crop = (slice(int(rows_[0]), int(rows_[-1]) + 1), slice(int(cols_[0]), int(cols_[-1]) + 1))
        lab = ds.labels[i]
        row[0].imshow(img.permute(1, 2, 0).numpy()[crop])
        row[0].set_title(f"{lab.recording[-8:]} t{lab.t:g}", fontsize=7)
        row[1].imshow(tgt.numpy()[crop], cmap="inferno", vmin=0, vmax=1)
        row[1].set_title("target", fontsize=7)
        for ax, n in zip(row[2:], names):
            p: np.ndarray = preds[n][i][crop]
            ax.imshow(p, cmap="inferno", vmin=0, vmax=1)
            hit = "" if tgt.max() <= 0 else (" hit" if tgt.numpy()[crop].flat[p.argmax()] > 0
                                              else " miss")
            ax.set_title(f"{n}: max {p.max():.2f}{hit}", fontsize=7)
        p = preds[first_ooal][i][crop]
        row[-1].imshow(p / max(float(p.max()), 1e-6), cmap="inferno", vmin=0, vmax=1)
        row[-1].set_title(f"{first_ooal} / its max", fontsize=7)
        for ax in row:
            ax.axis("off")
    out = OUT_DIR / f"{set_name}_sheet.png"
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Score our checkpoint and OOAL on each requested set."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sets", nargs="+", default=["validation", "bench"],
                    choices=["validation", "bench"])
    ap.add_argument("--ckpt", type=Path, default=None, help="default: README's best run")
    ap.add_argument("--rerun-ooal", action="store_true")
    args = ap.parse_args(argv)

    ckpt: Path = args.ckpt or best_checkpoint()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ours = AffordGlide().to(dev)
    ours.load_state_dict(torch.load(ckpt, map_location=dev))
    ours.eval()
    ours_name = f"ours ({ckpt.parent.name})"
    notes = {"validation": "Held-out recordings, unseen by both models.",
             "bench": "11-26 bench bags: training data of our 2026-12-03 model, unseen by "
                      "OOAL. An upper bound for ours."}

    for set_name in args.sets:
        labs = eval_set(set_name)
        ooal = {f"OOAL {h}x{w}": ooal_maps(set_name, labs, (h, w), args.rerun_ooal)
                for h, w in OOAL_SIZES}
        ds = SeatHeatmapDataset(labs)
        scores = {n: Scores(n) for n in [ours_name, *ooal]}
        preds: dict[str, list[np.ndarray]] = {n: [] for n in scores}
        for i in range(len(ds)):
            img, tgt, valid = ds[i]
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                p: torch.Tensor = ours(img[None].to(dev))[0].float().cpu()
            maps = {ours_name: p} | {n: to_target_grid(m[i]) for n, m in ooal.items()}
            for n, m in maps.items():
                scores[n].add(m, tgt, valid, labs[i].recording)
                preds[n].append(m.half().numpy())   # float16 keeps RAM ~0.5 GB per model
        rows = [s.summary() for s in scores.values()]
        recs = sorted({lab.recording for lab in labs})
        rec_rows = ["| Recording | " + " | ".join(scores) + " |",
                    "| --- |" + " --- |" * len(scores)]
        for r in recs:
            cells = []
            for s in scores.values():
                h, n = s.rec_hits.get(r, [0, 0])
                cells.append(f"{h / n:.2f} ({h}/{n})" if n else "-")
            rec_rows.append(f"| {r.removeprefix('rosbag2_alpha_033_')} | " + " | ".join(cells) + " |")
        n_seat = sum(bool(lab.seats) for lab in labs)
        print(write_tables(set_name, rows, len(labs), n_seat, rec_rows, notes[set_name]))
        print(f"-> {draw_sheet(set_name, ds, preds)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
