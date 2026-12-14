"""Score every model of the EC 518 report on the same frames (for ``main_results.py``).

One pass over each evaluation set scores, against the same auto-label targets:

- every training run whose checkpoint loads (:data:`RUNS`), so the ablation table compares
  runs on identical frames and labels (``demos/README.md``'s ranking does not: each run
  was scored on its own evaluation set at the time);
- OOAL's ``sit on`` map at two input sizes (cached by ``demos/compare_ooal.py``);
- a category-detector baseline: COCO YOLO26n chair, couch and bench boxes
  (:func:`yolo_map`);
- the all-zeros prediction (for the loss ratio).

Results are cached in ``data/afford_eval/scores.json``; ``--rescore`` in
``main_results.py`` recomputes them.

Run on its own (prints the tables)::

    uv run python -m demos.afford.evaluate            # cached if present
    uv run python -m demos.afford.evaluate --rescore

Notes
-----
Sets (as :func:`demos.compare_ooal.eval_set`): ``validation`` = the two held-out
recordings (11-22 04-59-27 and 11-25 23-29-23, 639 frames), which none of the runs in
:data:`RUNS` trained on; ``bench`` = the 11-26 bench bags, training data of every run
from 2026-12-03 on, so an upper bound for those.

Metrics are :class:`demos.compare_ooal.Scores` (peak hit, frame AUROC, pixel AP, best
IoU, mean seat/empty peaks) plus the masked MSE of the raw output against the target
pooled over all valid pixels, and its ratio to the all-zeros prediction's
(``loss_vs_zero``; below 1 = better than predicting no seat anywhere).

The 11-26 and 11-27 ``*_lr_*`` / ``combined`` runs used the first head, a single 3x3
convolution from the 768 fused channels to the output (:func:`load_run` rebuilds it;
the upsampling is assumed bilinear, as now).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from demos.compare_ooal import (OOAL_SIZES, Scores, eval_set, ooal_maps,  # noqa: E402
                                to_target_grid)
from src.model.affordance import AffordGlide  # noqa: E402
from src.model.dataset import FrameLabel, SeatHeatmapDataset, pad_to_stride  # noqa: E402

RUNS_DIR: Path = ROOT / "data" / "runs"
CACHE: Path = ROOT / "data" / "afford_eval" / "scores.json"
SETS: tuple[str, ...] = ("validation", "bench")


@dataclass(frozen=True)
class Run:
    """A training run in the ablation, in the order it was made."""

    name: str        # folder in data/runs
    head: str        # "linear" (first head) or "mlp" (Eq. 5)
    change: str      # what changed from the previous row (LaTeX)
    group: str = ""  # runs with the same group are one table row (a sweep)


RUNS: tuple[Run, ...] = (
    Run("2026-11-26_lr_3e-5", "linear", r"1-layer head, first recordings", "lr"),
    Run("2026-11-26_lr_1e-4", "linear", r"1-layer head, first recordings", "lr"),
    Run("2026-11-26_lr_3e-4", "linear", r"1-layer head, first recordings", "lr"),
    Run("2026-11-26_lr_1e-3", "linear", r"1-layer head, first recordings", "lr"),
    Run("2026-11-27_combined_lr_3e-4", "linear", r"+ detector cross-check"),
    Run("2026-11-27_14-15-25", "mlp", r"+ 2-layer head (Eq.~\ref{eq:head})"),
    Run("2026-11-28_with_1125", "mlp", r"+ seven more recordings"),
    Run("2026-12-03_with_1126_yoloweight", "mlp", r"+ bench recordings"),
    Run("2026-12-04_with_ade", "mlp", r"+ ADE, raw labels"),
    Run("2026-12-04_with_ade_seats_v2", "mlp", r"seat filter, flat targets"),
    Run("2026-12-04_with_ade_heatmap", "mlp", r"seat filter, peaked targets"),
    Run("2026-12-04_with_ade_heatmap_lr_5e-5", "mlp", r"half learning rate"),
)
FINAL: str = "2026-12-04_with_ade_heatmap"
GLIDE_ONLY: str = "2026-12-03_with_1126_yoloweight"
YOLO_NAME: str = "COCO YOLO26n boxes"
YOLO_CLASSES: dict[int, str] = {13: "bench", 56: "chair", 57: "couch"}   # COCO ids
YOLO_CONF: float = 0.05     # as src.model.yolo_check


def load_run(run: Run, dev: torch.device) -> AffordGlide:
    """The run's ``best.pt`` in an :class:`AffordGlide` with the head it was trained with."""
    with contextlib.redirect_stdout(io.StringIO()):
        m = AffordGlide()
    if run.head == "linear":
        m.heatmap_head = nn.Sequential(nn.Conv2d(768, 1, kernel_size=3, padding=1),
                                       nn.Upsample(scale_factor=8, mode="bilinear"))
    m.load_state_dict(torch.load(RUNS_DIR / run.name / "best.pt", map_location="cpu"))
    return m.to(dev).eval()


def yolo_map(det: object, h: int, w: int) -> npt.NDArray[np.float32]:
    """Category-detector heatmap from one YOLO result (COCO seats only).

    Returns
    -------
    np.ndarray
        (h, w) float32. Each chair/couch/bench box becomes a pyramid peaking at its
        centre with the box's confidence; boxes combine by pixelwise max.

    Notes
    -----
    ``m(u) = max_b conf_b * d_b(u) / max d_b``, ``d_b`` the distance from ``u`` to the
    nearest edge of box ``b`` (0 outside): the box analogue of the peaked targets, so
    the map's peak is the most confident box's centre.
    """
    out: npt.NDArray[np.float32] = np.zeros((h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    boxes = det.boxes      # type: ignore[attr-defined]
    for (x1, y1, x2, y2), c, k in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                      boxes.cls.cpu().numpy().astype(int)):
        if k not in YOLO_CLASSES:
            continue
        d = np.minimum(np.minimum(xs - x1, x2 - xs), np.minimum(ys - y1, y2 - ys))
        dmax = max(min(x2 - x1, y2 - y1) / 2, 1e-3)
        np.maximum(out, np.clip(d / dmax, 0, 1) * float(c), out=out)
    return out


def score_set(set_name: str, dev: torch.device) -> dict[str, object]:
    """Score all models on one set.

    Returns
    -------
    dict
        ``n_frames``, ``n_seat``, ``recordings`` (name -> [frames, seat frames]),
        ``models`` (name -> metrics, with ``rec_hits`` and ``loss_vs_zero``) and
        ``frames`` (per-frame peak and hit of the final, Glide-only, YOLO and OOAL
        models, for picking figure examples).
    """
    from ultralytics import YOLO      # only needed here

    labs: list[FrameLabel] = eval_set(set_name)
    ds = SeatHeatmapDataset(labs)
    ours = {r.name: load_run(r, dev) for r in RUNS}
    ooal = {f"OOAL {h}x{w}": ooal_maps(set_name, labs, (h, w), False) for h, w in OOAL_SIZES}
    with contextlib.redirect_stdout(io.StringIO()):
        yolo = YOLO("yolo26n.pt")
    names = [*ours, *ooal, YOLO_NAME]
    scores = {n: Scores(n) for n in names}
    sq = {n: 0.0 for n in names}
    sq_zero, n_valid = 0.0, 0.0
    keep = (FINAL, GLIDE_ONLY, YOLO_NAME, "OOAL 336x588")
    frames: list[dict[str, object]] = []
    for i, lab in enumerate(labs):
        img, tgt, valid = ds[i]
        maps: dict[str, torch.Tensor] = {}
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            x = img[None].to(dev)
            for n, m in ours.items():
                maps[n] = m(x)[0].float().cpu()
            bgr = cv2.cvtColor(ds.images[i], cv2.COLOR_RGB2BGR)
            det = yolo.predict(bgr, conf=YOLO_CONF, classes=list(YOLO_CLASSES),
                               verbose=False)[0]
        maps[YOLO_NAME] = pad_to_stride(torch.from_numpy(yolo_map(det, *bgr.shape[:2])), 0.0)
        for n, mp in ooal.items():
            maps[n] = to_target_grid(mp[i])
        v = valid.float()
        sq_zero += float((tgt ** 2 * v).sum())
        n_valid += float(v.sum())
        row: dict[str, object] = {"image": lab.image, "recording": lab.recording,
                                  "seat": bool(lab.seats)}
        for n, p in maps.items():
            scores[n].add(p, tgt, valid, lab.recording)
            sq[n] += float(((p - tgt) ** 2 * v).sum())
            if n in keep:
                pm = p.masked_fill(~valid, float("-inf"))
                k = int(pm.flatten().argmax())
                row[n] = {"peak": round(float(pm.max()), 4),
                          "hit": bool(tgt.flatten()[k] > 0) if lab.seats else None}
        frames.append(row)
    models: dict[str, dict[str, object]] = {}
    for n, s in scores.items():
        r: dict[str, object] = dict(s.summary())
        r["rec_hits"] = s.rec_hits
        r["loss"] = sq[n] / n_valid
        r["loss_vs_zero"] = sq[n] / max(sq_zero, 1e-12)
        models[n] = r
    recs: dict[str, list[int]] = {}
    for lab in labs:
        c = recs.setdefault(lab.recording, [0, 0])
        c[0] += 1
        c[1] += bool(lab.seats)
    return {"n_frames": len(labs), "n_seat": sum(bool(lab.seats) for lab in labs),
            "recordings": recs, "zero_loss": sq_zero / n_valid, "models": models,
            "frames": frames}


def load_scores(rescore: bool = False) -> dict[str, dict[str, object]]:
    """All sets' scores, from :data:`CACHE` unless missing or ``rescore``."""
    if CACHE.exists() and not rescore:
        return json.loads(CACHE.read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {s: score_set(s, dev) for s in SETS}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    """Print a summary table per set."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args(argv)
    sc = load_scores(args.rescore)
    for s, d in sc.items():
        print(f"\n{s}: {d['n_frames']} frames, {d['n_seat']} with seats")
        print(f"{'model':40s} hit   AUROC  AP    IoU   L/0   seatpk emptypk")
        for n, r in d["models"].items():      # type: ignore[union-attr]
            print(f"{n:40s} {r['peak_hit']:.3f} {r['frame_auroc']:.3f} {r['pixel_ap']:.3f} "
                  f"{r['best_iou']:.3f} {r['loss_vs_zero']:.3f} {r['seat_peak']:.2f}   "
                  f"{r['empty_peak']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
