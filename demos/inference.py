"""Load the affordance model, run it on one RGB image, and show the result.

Shows a figure with three panels: the image, the raw heatmap (0 = not sittable,
1 = most sittable), and the heatmap blended onto the image.

First time on this computer? Follow "Setup (laptop)" in the repo's README.md (install
uv, which brings its own Python; then ``uv sync``) and "Getting a trained model" right
below it. No separate Python install is needed.

After initial setup, run from the repo root (uv env)::

    uv run python demos/inference.py <MODEL_PATH> <RGB_IMAGE>

    # e.g. the current best model on the dev sample frame:
    uv run python demos/inference.py data/runs/2026-11-28_with_1125/best.pt \\
        data/nav/dev_samples/1/rgb.png

No model yet? Download the current best from Google Drive first:
``uv run python demos/best_model.py --download``. Any RGB image works (PNG/JPG, any
size); the model was trained on the robot's 640x360 forward camera.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `src` imports work
from src.model.infer import HeatmapPredictor, overlay  # noqa: E402


@dataclass
class Args():
    model_path: str | Path
    rgb_image: str | Path


def parse_args() -> Args:
    """Read the two paths from the command line."""
    p = argparse.ArgumentParser(description="Run the affordance model on one RGB image.")
    p.add_argument("model_path", type=Path, help="model checkpoint, e.g. data/runs/RUN/best.pt")
    p.add_argument("rgb_image", type=Path, help="RGB image (PNG/JPG)")
    a = p.parse_args()
    return Args(a.model_path, a.rgb_image)


def main(args: Args) -> int:
    """Load the model and image, predict the heatmap, and show the 3-panel figure."""
    for label, path in (("model", args.model_path), ("image", args.rgb_image)):
        if not Path(path).is_file():
            print(f"error: {label} file not found: {path}", file=sys.stderr)
            return 1

    model = HeatmapPredictor(Path(args.model_path))
    rgb: np.ndarray = np.asarray(Image.open(args.rgb_image).convert("RGB"))  # (H, W, 3) uint8
    heat: np.ndarray = model(rgb)                     # (H, W) float32 in [0, 1]
    print(f"{Path(args.rgb_image).name}: peak heat {heat.max():.2f} on {model.device}")

    # cv2 (loaded with the model code) points Qt at its own plugins; let matplotlib use its own.
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].imshow(rgb)
    ax[0].set_title("RGB image")
    im = ax[1].imshow(heat, cmap="inferno", vmin=0, vmax=1)
    ax[1].set_title("Heatmap")
    fig.colorbar(im, ax=ax[1], fraction=0.03)
    ax[2].imshow(overlay(rgb, heat))
    ax[2].set_title("Heatmap overlay (cyan + = peak)")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"{Path(args.model_path).parent.name} on {Path(args.rgb_image).name}")
    fig.tight_layout()
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main(parse_args()))
