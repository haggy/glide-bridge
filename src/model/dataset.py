"""Sittability heatmap dataset built from the Qwen + SAM auto-labels.

Each sample is a camera frame and its target heatmap, padded the same way as
:func:`src.model.main.to_input`. The target is the per-object distance transform of
the auto-labelled masks: 0 outside every object, rising to 1 at the point of each
object farthest from its edge.

Labels come from ``model-tests/qwen-autolabel/autolabel.py`` runs, one per
:class:`LabelSource` (a frames folder and the run folder labelling it):

- ``labels.jsonl``: one :class:`FrameLabel` per frame.
- ``masks/<frame stem>_<k>.png``: binary mask of seat ``k`` (255 = object).
- ``row_flags.csv``: frames whose boxes formed a suspiciously regular row.
- ``yolo_check.jsonl``: COCO YOLO26n's score for each seat box, from
  :mod:`src.model.yolo_check` (optional; missing means YOLO score 0).

Frames come from bags (``extract_frames.py``) or camera videos
(``extract_video_frames.py``), at 640x360 or 424x240; everything is resized to
:data:`FRAME_SIZE` so batches stack.

Examples
--------
Summarize the sources and the up-camera split::

    uv run python -m src.model.dataset
"""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image

# Torch is only needed by pad_to_stride and SeatHeatmapDataset (training). The label code
# above them (SOURCES, FrameLabel, usable_labels, ...) is plain numpy, and src.nav imports
# it in environments without torch: the uv env skips the `model` group on Intel Macs,
# which have no current PyTorch wheels. src.model.main imports torch and ultralytics too.
_TORCH_IMPORT_ERROR: ModuleNotFoundError | None = None
try:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset

    from src.model.main import PAD_VALUE, STRIDE
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "torchvision", "ultralytics"):
        raise
    _TORCH_IMPORT_ERROR = exc

    class Dataset:  # type: ignore[no-redef]
        """Stand-in base class so this module imports without torch."""


def _require_torch() -> None:
    """Raise a clear error when a torch-only part of this module is used without torch.

    Raises
    ------
    ModuleNotFoundError
        If torch (or the model code it backs) could not be imported.
    """
    if _TORCH_IMPORT_ERROR is not None:
        raise ModuleNotFoundError(
            f"{_TORCH_IMPORT_ERROR.name} is not installed; training/data-loading needs the "
            "`model` dependency group (uv) or the glide_ros conda env. Intel Macs have no "
            "current PyTorch wheels.") from _TORCH_IMPORT_ERROR

MODEL_TESTS: Path = Path(__file__).resolve().parents[3] / "model-tests/qwen-autolabel"
FRAMES_DIR: Path = MODEL_TESTS / "data/frames_1121_all"
LABELS_DIR: Path = MODEL_TESTS / "outputs/autolabel/bag_1121_all"
FRAME_SIZE: tuple[int, int] = (640, 360)    # (W, H) every frame is resized to


@dataclass(frozen=True)
class LabelSource:
    """A folder of frame PNGs and the autolabel run folder that labelled them."""

    frames_dir: Path
    labels_dir: Path


SOURCES: tuple[LabelSource, ...] = (
    # 11-21 bag, both cameras (up only for the first 42 s).
    LabelSource(FRAMES_DIR, LABELS_DIR),
    # 11-22 04-59-27 bag, up camera: a different building. Default validation set.
    LabelSource(MODEL_TESTS / "data/frames_1122_up", MODEL_TESTS / "outputs/autolabel/bag_1122_up"),
    # Up-camera videos from Drive: 07-10, 07-14, 11-21 08-27-30 and 11-23 01-19-36
    # (the last at every 3rd frame).
    LabelSource(MODEL_TESTS / "data/frames_videos", MODEL_TESTS / "outputs/autolabel/videos_up"),
    # The seven 11-25 bags (nav mode, ~5 fps up camera; lab, lecture hall, lobby,
    # classroom, hallways), up camera. Frames logged < 0.1 s apart share a file name, so
    # only one of each such pair was kept (1131 of 1620 frames).
    LabelSource(MODEL_TESTS / "data/frames_1125_up", MODEL_TESTS / "outputs/autolabel/bag_1125_up"),
    # The seven 11-26 bags, up camera: lab diff-drive test (03-56-45), built-in wooden
    # wall benches in a lobby/hall (06-55 to 06-58), curved steel pillar benches by an
    # entrance (07-05, 07-06). Same 0.1 s name collisions: 820 of 1123 frames.
    LabelSource(MODEL_TESTS / "data/frames_1126_up", MODEL_TESTS / "outputs/autolabel/bag_1126_up"),
)
# 11-22: a building the training data never saw. 11-25 23-29-23: a classroom full of
# chairs, from the same session as the other 11-25 training bags.
VAL_RECORDINGS: tuple[str, ...] = ("rosbag2_alpha_033_2026-11-22_04-59-27",
                                   "rosbag2_alpha_033_2026-11-25_23-29-23")

# Rules for leaving frames out of training; see the "Pre-processing" tab of the issue
# tracking doc (PP-1 and on).
GATE_BORDERLINE: tuple[float, float] = (0.2, 0.6)   # p_sit in [lo, hi): unsure empty frames
SEAT_CAP: int = 12                 # grounding stops at 12 objects, so the rest are missing
DUPLICATE_IOU: float = 0.9         # two boxes this similar are one object labelled twice
# Seat kinds we train on. A box with any other label ("wheelchair", "ledge", ...) is
# ignored (left out of the loss), not used as a target. "steps"/"stairs" are real
# staircases in the 11-22 bag: a last-resort seat, but still sittable.
SEAT_LABELS: frozenset[str] = frozenset(
    {"chair", "sofa", "couch", "armchair", "stool", "bench", "steps", "stairs"})
# Kinds COCO has no class for: YOLO can't confirm them, so their score is p_sit alone.
QWEN_ONLY_LABELS: frozenset[str] = frozenset({"stool", "steps", "stairs"})
# Keep a seat box if the weighted mean of p_sit and YOLO conf is >= this; see
# combined_score().
COMBINED_MIN: float = 0.5
# Weight of the YOLO confidence against Qwen's p_sit (weight 1) per label; others use
# YOLO_WEIGHT_DEFAULT. 2026-12-03 sweep over w = 1, 0.8, 0.5, 0.2 (issue tracker PP-10,
# sheets in data/plots/label_review/yolo_weight_new_*.png): chairs added at 0.8 are
# ~80% real, at 0.5 ~45%; benches added at 0.5 ~70% real, since COCO "bench" misses
# built-in wall benches. Below 0.5 mostly junk: p_sit is per frame, not per box.
YOLO_WEIGHT: dict[str, float] = {"chair": 0.8, "bench": 0.5}
YOLO_WEIGHT_DEFAULT: float = 0.8
# Stretches checked by eye and left out of training (frames and all their boxes):
# (recording, t_from_s, t_to_s, why).
EXCLUDE_RANGES: tuple[tuple[str, float, float, str], ...] = (
    ("rosbag2_alpha_033_2026-11-26_03-56-45", 96.5, 1e9,
     "parked under a desk: Qwen boxes the desk panel and a chair base as chairs"),
)
# Flagged as a regular row but checked by hand and kept.
ROW_FLAG_KEEP: frozenset[str] = frozenset({"down_t50.7", "up_t18.5", "up_t18.7"})

_NAME = re.compile(r"^(?P<rec>.+)_(?P<camera>up|down)_t(?P<t>\d+(?:\.\d+)?)\.png$")

# ADE Dataset Constants
DEFAULT_ADE20K_PATH: Path = Path(__file__).resolve().parents[2] / "data" / "ade20k" / "ADE20K_2016_07_26"
# Preprocessed ADE samples (see Ade20kDataset): <data_basepath>/../cache/<key>/. The key hashes
# FRAME_SIZE, the ADE_SEAT_CLASSES ids, the file list and this version, so changing any of
# those builds a new cache. Bump the version after any other change to how images or targets
# are made (e.g. _postprocess_seg_mask), or delete the old cache folder.
ADE_CACHE_VERSION: int = 1
# The ADE dataset includes "floor" and "ground" as sittable which dilutes the model's learned
# actual seating so we whitelist the known desirable seating from the data
# ADE20K class id -> name for the classes that count as seats. Ids are 1-based, as decoded
# from _seg.png (class = R // 10 * 256 + G; 0 = unlabeled), i.e. objectnames[id - 1] in
# index_ade20k.mat.
ADE_SEAT_CLASSES: dict[int, str] = {
    57: "armchair",
    181: "bench",
    209: "bleachers",
    471: "chair",
    472: "chair desk",
    474: "chairs desk",
    704: "deck chair, beach chair",
    705: "deck chairs",
    725: "desk chair",
    993: "folding chair",
    994: "folding chairs",
    1121: "grandstand, covered stand",
    1122: "grandstands",
    1702: "ottoman, pouf, pouffe, puff, hassock",
    2041: "racking chair",  # sic: a misspelled rocking chair in ADE
    2082: "reclining chair",
    2142: "rocking chair",
    2272: "seat",
    2278: "seating",
    2279: "seats",
    2447: "small chair",
    2473: "sofa, couch, lounge",
    2529: "staircase",
    2530: "stairs, steps",
    2531: "stairway, staircase",
    2559: "steel chair",
    2567: "step",
    2569: "step, stair",
    2570: "steps",
    2586: "stool",
    2587: "stools",
    2679: "swivel chair",
    3104: "rocking chair, rocker",
}


@dataclass
class Seat:
    """One labelled sittable object, in pixels of the original frame."""

    label: str
    box: list[float]      # [x1, y1, x2, y2], px
    point: list[float]    # [x, y], px
    mask_area: int = 0    # px
    index: int = 0        # k in masks/<frame stem>_<k>.png
    yolo_conf: float = 0.0   # best overlapping COCO seat detection (0: none)
    yolo_label: str = ""


@dataclass
class FrameLabel:
    """Auto-labels for one frame (a row of ``labels.jsonl``)."""

    image: str            # PNG file name
    width: int
    height: int
    p_sit: float          # gate probability that anything sittable is in view
    seats: list[Seat] = field(default_factory=list)
    error: str = ""
    source: LabelSource | None = None    # where the frame and its masks live
    ignored: list[Seat] = field(default_factory=list)   # boxes left out of the loss

    @property
    def recording(self) -> str:
        """Recording (bag) name, from the file name."""
        m = _NAME.search(self.image)
        assert m is not None
        return m["rec"]

    @property
    def camera(self) -> str:
        """``"up"`` or ``"down"``, from the file name."""
        return _parse_name(self.image)[0]

    @property
    def t(self) -> float:
        """Seconds since the camera's first frame in the bag, from the file name."""
        return _parse_name(self.image)[1]

    @property
    def key(self) -> str:
        """Short name such as ``up_t18.5``."""
        cam, t = _parse_name(self.image)
        return f"{cam}_t{t:g}"


def _parse_name(name: str) -> tuple[str, float]:
    """Camera and time from ``..._<camera>_t<seconds>.png``."""
    m = _NAME.search(name)
    if m is None:
        raise ValueError(f"can't read camera and time from {name!r}")
    return m["camera"], float(m["t"])


def load_labels(source: LabelSource = SOURCES[0]) -> list[FrameLabel]:
    """Read a run's ``labels.jsonl``.

    Parameters
    ----------
    source : LabelSource
        Frames folder and autolabel run folder.

    Returns
    -------
    list[FrameLabel]
        In file order, each with ``source`` set.
    """
    yolo: dict[str, list[dict]] = {}
    cache = source.labels_dir / "yolo_check.jsonl"
    if cache.exists():
        with open(cache) as fh:
            yolo = {r["image"]: r["seats"] for r in map(json.loads, fh)}
    out: list[FrameLabel] = []
    with open(source.labels_dir / "labels.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            ys = yolo.get(r["image"], [{}] * len(r["seats"]))
            seats = [Seat(s["label"], s["box"], s["point"], s.get("mask_area", 0), k,
                          y.get("yolo_conf", 0.0), y.get("yolo_label", ""))
                     for k, (s, y) in enumerate(zip(r["seats"], ys))]
            out.append(FrameLabel(r["image"], r["width"], r["height"], r["p_sit"], seats,
                                  r.get("error", ""), source))
    return out


def box_iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two ``[x1, y1, x2, y2]`` boxes."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def combined_score(label: FrameLabel, seat: Seat) -> float:
    """How sure the two labelers together are that ``seat`` is a seat.

    Parameters
    ----------
    label : FrameLabel
        The seat's frame (for Qwen's ``p_sit``).
    seat : Seat

    Returns
    -------
    float
        In [0, 1].

    Notes
    -----
    ``score = (p_sit + w * yolo_conf) / (1 + w)``, with ``p_sit`` Qwen's frame-level
    gate probability (Qwen gives no per-box score), ``yolo_conf`` the confidence of
    the best-overlapping COCO chair/couch/bench detection (IoU >= 0.3, else 0) and
    ``w`` = :data:`YOLO_WEIGHT` for the box's label (``w = 1`` is the plain mean). For
    kinds COCO has no class for (:data:`QWEN_ONLY_LABELS`), ``score = p_sit``.
    """
    if seat.label in QWEN_ONLY_LABELS:
        return label.p_sit
    w = YOLO_WEIGHT.get(seat.label, YOLO_WEIGHT_DEFAULT)
    return (label.p_sit + w * seat.yolo_conf) / (1 + w)


def split_seats(label: FrameLabel) -> FrameLabel:
    """Move boxes that fail :func:`combined_score` or :data:`SEAT_LABELS` to ``ignored``.

    Returns a copy; ``seats`` then holds only the training targets.
    """
    ok = [s for s in label.seats
          if s.label in SEAT_LABELS and combined_score(label, s) >= COMBINED_MIN]
    bad = [s for s in label.seats if s not in ok]
    return replace(label, seats=ok, ignored=label.ignored + bad)


def exclusion_reasons(label: FrameLabel, row_flagged: set[str]) -> list[str]:
    """Why a frame should be left out of training (empty list: keep it).

    Parameters
    ----------
    label : FrameLabel
        The frame's auto-labels.
    row_flagged : set of str
        Image names listed in ``row_flags.csv``.

    Returns
    -------
    list[str]
        Any of ``error``, ``excluded`` (:data:`EXCLUDE_RANGES`), ``borderline``, ``row``,
        ``cap``, ``duplicate``.

    Notes
    -----
    Called before :func:`split_seats`, on all boxes. ``borderline`` (``p_sit`` in
    :data:`GATE_BORDERLINE`) applies to empty frames only: frames with boxes are judged
    box by box with :func:`combined_score`.
    """
    s = label.seats
    why: list[str] = []
    if label.error:
        why.append("error")
    if any(label.recording == rec and lo <= label.t < hi for rec, lo, hi, _ in EXCLUDE_RANGES):
        why.append("excluded")
    if not s and GATE_BORDERLINE[0] <= label.p_sit < GATE_BORDERLINE[1]:
        why.append("borderline")
    if label.image in row_flagged and label.key not in ROW_FLAG_KEEP:
        why.append("row")
    if len(s) >= SEAT_CAP:
        why.append("cap")
    if any(box_iou(s[i].box, s[j].box) > DUPLICATE_IOU for i in range(len(s)) for j in range(i)):
        why.append("duplicate")
    return why


def usable_labels(source: LabelSource = SOURCES[0],
                  camera: str | None = None) -> tuple[list[FrameLabel], Counter[str]]:
    """Frames of one run that pass :func:`exclusion_reasons`.

    Parameters
    ----------
    source : LabelSource
    camera : str, optional
        ``"up"`` or ``"down"`` to keep one camera; None keeps both.

    Returns
    -------
    kept : list[FrameLabel]
        Passing frames, after :func:`split_seats`.
    dropped : Counter[str]
        Number of frames dropped for each reason (a frame can count under several).
    """
    flags_csv = source.labels_dir / "row_flags.csv"
    row_flagged: set[str] = set()
    if flags_csv.exists():
        with open(flags_csv) as fh:
            row_flagged = {r["image"] for r in csv.DictReader(fh)}
    kept: list[FrameLabel] = []
    dropped: Counter[str] = Counter()
    for lab in load_labels(source):
        if camera is not None and lab.camera != camera:
            continue
        why = exclusion_reasons(lab, row_flagged)
        dropped.update(why)
        if not why:
            kept.append(split_seats(lab))
    return kept, dropped


def load_sources(sources: tuple[LabelSource, ...] = SOURCES, camera: str | None = "up"
                 ) -> tuple[list[FrameLabel], Counter[str]]:
    """:func:`usable_labels` over several runs, skipping runs not labelled yet.

    Returns
    -------
    kept : list[FrameLabel]
    dropped : Counter[str]
    """
    kept: list[FrameLabel] = []
    dropped: Counter[str] = Counter()
    for src in sources:
        if not (src.labels_dir / "labels.jsonl").exists():
            print(f"skipping {src.labels_dir.name}: no labels.jsonl yet")
            continue
        k, d = usable_labels(src, camera)
        kept += k
        dropped += d
    return kept, dropped


def split_by_recording(labels: list[FrameLabel], val_recordings: tuple[str, ...] = VAL_RECORDINGS
                       ) -> tuple[list[FrameLabel], list[FrameLabel]]:
    """Validation = every frame of ``val_recordings``; training = the rest.

    Notes
    -----
    Holding out whole recordings keeps neighbouring, nearly identical frames out of
    both sets, and (for the 11-22 bag) tests a building the training data never saw.
    """
    val = [lab for lab in labels if lab.recording in val_recordings]
    train = [lab for lab in labels if lab.recording not in val_recordings]
    return train, val


def split_by_time(labels: list[FrameLabel], val_fraction: float = 0.2,
                  gap_s: float = 2.0) -> tuple[list[FrameLabel], list[FrameLabel]]:
    """Hold out the end of the recording for validation.

    Parameters
    ----------
    labels : list[FrameLabel]
    val_fraction : float
        Share of the recording's time span used for validation.
    gap_s : float
        Frames this close before the validation start are dropped from both sets.

    Returns
    -------
    train, val : list[FrameLabel]

    Notes
    -----
    ``t_val = t_max - val_fraction * (t_max - t_min)``. A random split would put nearly
    identical neighbouring frames (about 0.2 s apart) on both sides. Cutting by time
    keeps them apart, though the robot can still revisit the same chairs later in the
    recording. Up and down frames from the same moment land on the same side.
    """
    ts = [lab.t for lab in labels]
    t_val = max(ts) - val_fraction * (max(ts) - min(ts))
    train = [lab for lab in labels if lab.t < t_val - gap_s]
    val = [lab for lab in labels if lab.t >= t_val]
    return train, val


def seat_heatmap(masks: list[np.ndarray], height: int, width: int) -> np.ndarray:
    """Target heatmap from object masks.

    Parameters
    ----------
    masks : list of np.ndarray
        (H, W) bool masks, one per object.
    height, width : int
        Frame size, used when there are no masks.

    Returns
    -------
    np.ndarray
        (H, W) float32 in [0, 1].

    Notes
    -----
    For each mask, ``d = distanceTransform(mask)`` (px to the nearest pixel outside it)
    and ``h_k = d / max(d)``, so every object peaks at 1 whatever its size. Objects
    are combined with ``max_k h_k``, so overlaps don't add up past 1.
    """
    heat: np.ndarray = np.zeros((height, width), np.float32)
    for m in masks:
        d: np.ndarray = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        if d.max() > 0:
            np.maximum(heat, d / d.max(), out=heat)
    return heat


def pad_to_stride(x: torch.Tensor, value: float) -> torch.Tensor:
    """Pad the last two dims up to a multiple of ``STRIDE``, split evenly as in ``to_input``."""
    _require_torch()
    pad_h: int = -x.shape[-2] % STRIDE
    pad_w: int = -x.shape[-1] % STRIDE
    top, left = pad_h // 2, pad_w // 2
    return F.pad(x, (left, pad_w - left, top, pad_h - top), value=value)


class SeatHeatmapDataset(Dataset):
    """Frames, target heatmaps and valid-pixel masks, all in memory.

    Parameters
    ----------
    labels : list[FrameLabel]
        Frames to use, e.g. from :func:`split_by_recording`. Each label's ``source``
        says where its frame and masks are.
    flip : bool
        Mirror each sample left-right with probability 0.5 (training augmentation).

    Notes
    -----
    ``__getitem__`` returns ``(image, target, valid)``:

    - image: (3, H', W') float32 RGB in [0, 1], padded with YOLO gray.
    - target: (H', W') float32 heatmap, 0 in the padding.
    - valid: (H', W') bool, True on real frame pixels outside every ignored box, so
      the loss skips padding and boxes that failed the label checks.

    with H', W' the :data:`FRAME_SIZE` rounded up to a multiple of 32 (384x640).
    Frames of another size are resized first (bilinear; masks nearest, before the
    distance transform, so every object still peaks at 1). Targets are built once at
    construction (about 1 MB per frame, image + target).
    """

    def __init__(self, labels: list[FrameLabel], flip: bool = False) -> None:
        _require_torch()
        self.labels = labels
        self.flip = flip
        self.images: list[np.ndarray] = []     # each (H, W, 3) uint8 RGB
        self.targets: list[np.ndarray] = []    # each (H, W) float16
        self.valid: list[np.ndarray] = []      # each (H, W) bool
        for lab in labels:
            if lab.source is None:
                raise ValueError(f"{lab.image}: no source; load labels with load_labels()")
            rgb: np.ndarray = np.array(Image.open(lab.source.frames_dir / lab.image).convert("RGB"))
            stem = Path(lab.image).stem
            masks = [np.array(Image.open(lab.source.labels_dir / "masks" / f"{stem}_{s.index}.png"))
                     > 127 for s in lab.seats]
            sx, sy = FRAME_SIZE[0] / rgb.shape[1], FRAME_SIZE[1] / rgb.shape[0]
            if rgb.shape[1::-1] != FRAME_SIZE:
                rgb = cv2.resize(rgb, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
                masks = [cv2.resize(m.astype(np.uint8), FRAME_SIZE,
                                    interpolation=cv2.INTER_NEAREST) > 0 for m in masks]
            self.images.append(rgb)
            self.targets.append(seat_heatmap(masks, *rgb.shape[:2]).astype(np.float16))
            valid: np.ndarray = np.ones(rgb.shape[:2], bool)
            for s in lab.ignored:    # box in original px -> FRAME_SIZE px
                x1, y1, x2, y2 = s.box
                valid[int(y1 * sy):int(np.ceil(y2 * sy)), int(x1 * sx):int(np.ceil(x2 * sx))] = False
            self.valid.append(valid)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img: torch.Tensor = torch.from_numpy(self.images[i]).permute(2, 0, 1).float() / 255
        tgt: torch.Tensor = torch.from_numpy(self.targets[i]).float()
        valid: torch.Tensor = torch.from_numpy(self.valid[i])
        if self.flip and torch.rand(()) < 0.5:
            img, tgt, valid = img.flip(-1), tgt.flip(-1), valid.flip(-1)
        return (pad_to_stride(img, PAD_VALUE), pad_to_stride(tgt, 0.0),
                pad_to_stride(valid, False))


@dataclass
class AdeDatasetItem:
    """
    A single observation from the ADE dataset

    - has_relationship_info: True if we have an associated relationship file for the image
    - image: (3, H', W') float32 RGB in [0, 1], padded with YOLO gray.
    - heatmap: (H', W') float32 heatmap, 0 in the padding.
    - valid: (H', W') bool, True on real frame pixels outside every ignored box, so
      the loss skips padding and boxes that failed the label checks.
    """
    has_relationship_info: bool
    image: torch.Tensor
    heatmap: torch.Tensor
    valid_box_mask: torch.Tensor


class Ade20kDataset(Dataset):
    """ADE20K images with ADE-Affordance seat targets, as ``(image, target, valid)``.

    Parameters
    ----------
    data_basepath : Path
        The ``ADE20K_2016_07_26`` folder.
    include_missing_rel : bool
        Also list images without a ``*_relationship.txt`` (their target is all zeros).
    cache : bool
        Serve samples from the preprocessed cache, building it first if it doesn't exist.
        False runs the full pipeline (decode, resize, filter, heatmap) on every access.
    cache_workers : int, optional
        Processes used to build the cache (default: all CPUs).

    Notes
    -----
    The cache holds, for every listed image in order, the 640x360 RGB (uint8) and the
    target heatmap (float16) exactly as :meth:`_load_arrays` makes them, in
    ``<data_basepath>/../cache/<key>/``:

    - ``rgb.npy``: (N, 360, 640, 3) uint8, about 0.69 MB per image.
    - ``target.npy``: (N, 360, 640) float16, about 0.46 MB per image.
    - ``has_rel.npy``: (N,) bool.
    - ``manifest.json``: the key's inputs and the file list; written last, so a cache
      without it is incomplete and gets rebuilt.

    For the 10,011 images with relationship files that is about 11.5 GB, built once in
    about a minute or two on 16 cores. Both arrays are memory-mapped, so DataLoader
    workers share the page cache instead of each loading a copy. ``key`` is a hash of
    :data:`ADE_CACHE_VERSION`, :data:`FRAME_SIZE`, the :data:`ADE_SEAT_CLASSES` ids,
    ``include_missing_rel`` and the file list; bump :data:`ADE_CACHE_VERSION` when the
    pipeline changes in any other way.
    """

    def __init__(self, data_basepath: Path = DEFAULT_ADE20K_PATH, include_missing_rel: bool = True,
                 cache: bool = True, cache_workers: int | None = None) -> None:
        super().__init__()
        _require_torch()
        self._data_basepath = data_basepath
        self._include_missing_rel = include_missing_rel
        self._train_basepath = data_basepath / "images" / "training"
        self._val_basepath = data_basepath / "images" / "validation"
        self._len: int = -1
        self._img_files: list[Path] = []
        self._load()
        self._cache_dir: Path | None = None
        self._rgb: np.ndarray | None = None       # (N, H, W, 3) uint8 memmap, opened lazily
        self._target: np.ndarray | None = None    # (N, H, W) float16 memmap
        self._has_rel: np.ndarray | None = None   # (N,) bool
        if cache:
            self._cache_dir = self._ensure_cache(cache_workers or os.cpu_count() or 1)


    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cache_dir is None:
            next_item = self._get_dataset_item(self._img_files[idx])
        else:
            if self._rgb is None:    # open per process: workers each map the same files
                self._rgb = np.load(self._cache_dir / "rgb.npy", mmap_mode="r")
                self._target = np.load(self._cache_dir / "target.npy", mmap_mode="r")
                self._has_rel = np.load(self._cache_dir / "has_rel.npy")
            assert self._target is not None and self._has_rel is not None
            next_item = self._to_item(bool(self._has_rel[idx]), np.array(self._rgb[idx]),
                                      np.array(self._target[idx], dtype=np.float32))
        return (next_item.image, next_item.heatmap, next_item.valid_box_mask)

    def _cache_key(self) -> tuple[str, dict]:
        """Hash of everything that decides the cached arrays, and the inputs it hashes."""
        info = {"version": ADE_CACHE_VERSION, "frame_size": list(FRAME_SIZE),
                "seat_class_ids": sorted(ADE_SEAT_CLASSES),
                "include_missing_rel": self._include_missing_rel,
                "files": [str(p.relative_to(self._data_basepath)) for p in self._img_files]}
        return hashlib.sha1(json.dumps(info).encode()).hexdigest()[:12], info

    def _ensure_cache(self, workers: int) -> Path:
        """Return the cache folder for this dataset, building it if it's missing.

        Parameters
        ----------
        workers : int
            Processes for the build.

        Returns
        -------
        Path
            ``<data_basepath>/../cache/<key>/``.
        """
        key, info = self._cache_key()
        out = self._data_basepath.parent / "cache" / key
        if (out / "manifest.json").exists():
            return out
        out.mkdir(parents=True, exist_ok=True)
        n, (w, h) = len(self._img_files), FRAME_SIZE
        print(f"building ADE cache {out} ({n} images, {n * h * w * 5 / 1e9:.1f} GB, "
              f"{workers} processes)...")
        rgb = np.lib.format.open_memmap(out / "rgb.npy", "w+", np.uint8, (n, h, w, 3))
        target = np.lib.format.open_memmap(out / "target.npy", "w+", np.float16, (n, h, w))
        has_rel: np.ndarray = np.zeros(n, bool)
        t0 = time.time()
        with mp.get_context("fork").Pool(workers, _ade_build_init, (self,)) as pool:
            for k, (i, rel, im, tg) in enumerate(pool.imap_unordered(_ade_build_one, range(n), 16)):
                rgb[i], target[i], has_rel[i] = im, tg, rel
                if (k + 1) % 1000 == 0 or k + 1 == n:
                    print(f"  {k + 1}/{n}  {time.time() - t0:.0f} s")
        rgb.flush()
        target.flush()
        del rgb, target
        np.save(out / "has_rel.npy", has_rel)
        (out / "manifest.json").write_text(json.dumps(
            info | {"key": key, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "seconds": round(time.time() - t0)}, indent=1))
        return out


    def _load(self) -> None:
        all_paths: list[Path] = []
        all_paths.extend(list(self._train_basepath.rglob("*.jpg")))
        all_paths.extend(list(self._val_basepath.rglob("*.jpg")))

        for img_path in all_paths:
            has_rel: bool = self._get_rel_for_image(img_path) is not None
            if not has_rel and not self._include_missing_rel:
                continue

            self._img_files.append(img_path)

        self._len = len(self._img_files)


    def _get_dataset_item(self, img_path: Path) -> AdeDatasetItem:
        """Run the full pipeline for one image (no cache)."""
        return self._to_item(*self._load_arrays(img_path))

    def _load_arrays(self, img_path: Path) -> tuple[bool, npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
        """Decode, resize and build the target for one image: what the cache stores.

        Returns
        -------
        has_rel_file : bool
        rgb : np.ndarray
            (360, 640, 3) uint8 RGB.
        target : np.ndarray
            (360, 640) seat heatmap in [0, 1].
        """
        imga: npt.NDArray[np.uint8] = np.asarray(Image.open(img_path).convert("RGB")).astype(np.uint8)

        # Images from this dataset are all over the place so we need to resize every time
        if imga[..., -1].shape != FRAME_SIZE:
            imga = cv2.resize(imga, FRAME_SIZE, interpolation=cv2.INTER_LINEAR)
        
        has_rel_file, raw_seg = self._get_base_seg_mask(imga, img_path)
        sega = raw_seg
        if has_rel_file:
            if sega[..., -1].shape != FRAME_SIZE:
                sega = cv2.resize(raw_seg, FRAME_SIZE, interpolation=cv2.INTER_NEAREST)

            sega = self._postprocess_seg_mask(sega.astype(int), rel_path=self._get_rel_for_image(img_path))
        else:
            # Since there's no relationship file, just create an empty mask
            # Need to reverse the order of frame size (W,H) -> (H,W) for numpy
            sega = np.zeros(FRAME_SIZE[::-1], dtype=np.uint8)

        return has_rel_file, imga, sega.astype(np.float32)

    def _to_item(self, has_rel_file: bool, imga: npt.NDArray[np.uint8],
                 sega: npt.NDArray[np.float32]) -> AdeDatasetItem:
        """Tensors for one sample, padded like the Glide frames.

        Parameters
        ----------
        has_rel_file : bool
        imga : np.ndarray
            (360, 640, 3) uint8 RGB.
        sega : np.ndarray
            (360, 640) float32 target heatmap.
        """
        # Get image and create tensor of shape (C=3, H, W)
        img: torch.Tensor = torch.from_numpy(imga).permute(2, 0, 1).float() / 255

        # Get the heatmask and create tensor of shape (H, W)
        seg: torch.Tensor = torch.from_numpy(sega).float()

        # The valid boxes are unused in the ADE dataset so we just return 
        # true for all to signify all valid
        valid = torch.ones(seg.shape).bool()

        img, seg, valid = (
            pad_to_stride(img, PAD_VALUE),
            pad_to_stride(seg, 0.0),
            pad_to_stride(valid, False)
        )

        return AdeDatasetItem(
            has_relationship_info=has_rel_file,
            image=img,
            heatmap=seg,
            valid_box_mask=valid,
        )

    def _get_rel_for_image(self, img_path: Path) -> Path | None:
        """
        The relationship file contains the marker for all values in the seg
        mask that are sittable (among other things)
        """
        relpath: Path = img_path.parent / f"{img_path.stem}_relationship.txt"
        return relpath if relpath.exists() else None


    def _get_base_seg_mask(self, imga: npt.NDArray[np.uint8], img_path: Path) -> tuple[bool, npt.NDArray[np.uint8]]:
        """
        Loads the base segment mask image for the given RGB image

        Inputs:
        ---------
        imga: (H, W, C) array of the RGB image
        img_path: The path to the RGB image
        
        Returns:
        ----------
        tuple containing the flag for the existence of a rel file and a segment mask (H, W) all 0's and 1's
        """
        
        relpath = self._get_rel_for_image(img_path)
        if not relpath:
            return False, np.zeros(imga.shape[:2], dtype=np.uint8)
        
        # Now we create a mask by setting all the sittable cells in the segment
        # image to 1, 0 otherwise
        segpath = img_path.parent / f"{img_path.stem}_seg.png"
        
        return True, np.asarray(Image.open(segpath).convert("RGB"), dtype=np.uint8)

    def _postprocess_seg_mask(self, raw_seg: npt.NDArray[np.uint8], rel_path: Path) -> npt.NDArray[np.float32]:
        """
        Segmentation Mask Overview: 
        The segmentation image is RGB coded but ADE20K has over 3000 classes
        so it needs more than one 8 bit channel to store them
        The R and G channels together form the class ID (cls = R // 10 * 256 + G)
        The B channel is the instance map, i.e. what object instance
        each pixel maps to

        """
        # This filters to truly sittable i.e. not occupied, dangerous, broken, etc
        sittable_classes: list[int] = []
        with open(rel_path, "r") as rf:
            sittable_classes.extend(
                [int(l.split('#')[0]) for l in str(rf.read()).split("\n")
                    if l.strip() and l.split('#')[1].strip() == '6']
            )

        seg = raw_seg
        
        # (H, W) boolean mask where True means the pixel is sittable
        sit_mask = np.isin(seg[..., 2], sittable_classes)
        # Set any areas that are not truly sittable to 0 so we ignore them
        seg[~sit_mask] = 0

        # B is in the instance ID per pixel
        # class IDs come from R and G below
        R, G, B = seg[..., 0], seg[..., 1], seg[..., 2]

        # Now that we have surfaces considered sittable by
        # ADE dataset, we filter to object class IDs that the Glide user 
        # would be interested in. We do this to avoid masking surfaces
        # like the floor or earth
        cls_ids = R // 10 * 256 + G
        allowed_class_ids = ADE_SEAT_CLASSES.keys()

        # Ultimately what we need to do is mask off (set to 0) any pixel
        # in B where the associated pixel in class IDs matrix is not
        # in the whitelist
        allowed_cls_mask = np.isin(cls_ids, list(allowed_class_ids))
        B[~allowed_cls_mask] = 0

        # Peaked target like the Glide frames: one distance-transform heatmap per
        # remaining seat instance (1 at its core, 0 off seats), see seat_heatmap
        seat_ids = np.unique(B[B > 0])
        return seat_heatmap([B == i for i in seat_ids], *B.shape)


# Cache-build workers (module level so the pool can pickle them). The dataset is handed to
# each worker once, by the initializer, instead of with every task.
_BUILD_DS: Ade20kDataset | None = None


def _ade_build_init(ds: Ade20kDataset) -> None:
    """Pool initializer: keep the dataset for :func:`_ade_build_one`."""
    global _BUILD_DS
    _BUILD_DS = ds
    cv2.setNumThreads(1)    # one image per process; don't oversubscribe the CPUs


def _ade_build_one(i: int) -> tuple[int, bool, np.ndarray, np.ndarray]:
    """Arrays for image ``i`` of the dataset: ``(i, has_rel, rgb uint8, target float16)``."""
    assert _BUILD_DS is not None
    rel, rgb, target = _BUILD_DS._load_arrays(_BUILD_DS._img_files[i])
    return i, rel, rgb, target.astype(np.float16)



if __name__ == "__main__":
    # kept, dropped = load_sources(camera="up")
    # train, val = split_by_recording(kept)
    # print(f"usable up-camera frames: {len(kept)} ({sum(bool(x.seats) for x in kept)} with "
    #       f"seats); dropped: {dict(dropped)}")
    # print(f"seat boxes: {sum(len(x.seats) for x in kept)} kept "
    #       f"{dict(Counter(s.label for x in kept for s in x.seats))}; "
    #       f"{sum(len(x.ignored) for x in kept)} ignored "
    #       f"{dict(Counter(s.label for x in kept for s in x.ignored))}")
    # for rec, n in sorted(Counter(x.recording for x in kept).items()):
    #     part = [x for x in kept if x.recording == rec]
    #     print(f"  {rec:48s} {n:5d} frames  {sum(len(x.seats) for x in part):5d} seats  "
    #           f"{sum(len(x.ignored) for x in part):4d} ignored  "
    #           f"{sum(not x.seats for x in part):4d} empty")
    # for name, part in (("train", train), ("val", val)):
    #     print(f"{name}: {len(part)} frames, {sum(len(x.seats) for x in part)} seats, "
    #           f"{sum(not x.seats for x in part)} empty")

    ds = Ade20kDataset(include_missing_rel=False)
    print(f"Loaded {len(ds)} items")

    import time

    t0 = time.perf_counter()
    for i in range(100):
        ds[i]

    print(f"Load of 100 items: {time.perf_counter() - t0:.3f} s")
