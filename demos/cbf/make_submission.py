#!/usr/bin/env python3
"""Build the paper's code ZIP (Gradescope part 2) and check it runs on its own.

The ZIP holds exactly what ``main_results.py`` needs to regenerate every figure:

    main_results.py          <- demos/cbf/main_results.py
    readme.md                <- demos/cbf/submission_readme.md
    requirements.txt         numpy, matplotlib, opencv-python-headless
    src/__init__.py, src/nav/__init__.py, src/nav/navfn.py
    src/planner_cbf/*.py
    data/cbf_frames/<bag>/   frames.npz, meta.json, overlay/*.jpg  (main_results.SCENES)

Run (uv env, from the repo root)::

    uv run python demos/cbf/export_frames.py         # first, if the frames are missing
    uv run python demos/cbf/make_submission.py       # -> dist/me570_code.zip, then checks it
    uv run python demos/cbf/make_submission.py --no-check

The check extracts the ZIP to a temporary folder, makes a fresh venv with only
``requirements.txt`` (``uv venv`` + ``uv pip install``; uses uv's cache), runs
``python main_results.py`` there in isolated mode, and confirms every expected output
exists. It prints the ZIP size and the run time.

Notes
-----
The guidelines (``me570_final_paper_guidelines.pdf``) require ``main_results.py`` and
``readme.md`` at the ZIP root; running ``main_results.py`` must produce all the paper's
figures.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "demos" / "cbf"))

REQUIREMENTS: str = """\
numpy>=1.24
matplotlib>=3.7
opencv-python-headless>=4.8
"""
CODE: tuple[str, ...] = ("src/__init__.py", "src/nav/__init__.py", "src/nav/navfn.py")
EXPECTED: tuple[str, ...] = (
    "fig_pipeline_camera.pdf", "fig_pipeline_plan.pdf", "fig_pipeline_zoom.pdf",
    "fig_legend.pdf", "fig_seeds_0.pdf", "fig_seeds_1.pdf", "fig_seeds_2.pdf",
    "fig_sequence.pdf", "fig_approach_ok.pdf", "fig_approach_fail.pdf",
    "fig_approach_lead.pdf", "fig_cbf_sweep.pdf", "table_metrics.tex", "metrics.csv",
    "table_approach.tex", "approach.csv", "table_filters.tex", "filters.csv", "results.json")


def members() -> list[tuple[Path, str]]:
    """(source file, path in the ZIP) for every file to pack."""
    import main_results                      # demos/cbf/main_results.py: SCENES
    out: list[tuple[Path, str]] = [
        (REPO_ROOT / "demos/cbf/main_results.py", "main_results.py"),
        (REPO_ROOT / "demos/cbf/submission_readme.md", "readme.md"),
    ]
    out += [(REPO_ROOT / c, c) for c in CODE]
    out += [(f, f"src/planner_cbf/{f.name}")
            for f in sorted((REPO_ROOT / "src/planner_cbf").glob("*.py"))]
    for bag in main_results.SCENES:
        d = REPO_ROOT / "data/cbf_frames" / bag
        if not (d / "frames.npz").exists():
            raise SystemExit(f"{d} missing: uv run python demos/cbf/export_frames.py")
        out += [(f, f.relative_to(REPO_ROOT).as_posix())
                for f in sorted(d.rglob("*")) if f.is_file()]
    return out


def build(zip_path: Path) -> Path:
    """Write the ZIP; returns its path."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in members():
            z.write(src, arc)
        z.writestr("requirements.txt", REQUIREMENTS)
    return zip_path


def check(zip_path: Path) -> bool:
    """Extract, install ``requirements.txt`` into a fresh venv, run, check outputs."""
    uv = shutil.which("uv")
    if uv is None:
        print("check skipped: uv not found", file=sys.stderr)
        return False
    with tempfile.TemporaryDirectory(prefix="me570_zip_check_") as tmp:
        root = Path(tmp) / "unzipped"
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
        venv = Path(tmp) / "venv"
        subprocess.run([uv, "venv", "-q", "-p", "3.12", str(venv)], check=True)
        py = venv / "bin" / "python"
        subprocess.run([uv, "pip", "install", "-q", "-p", str(py), "-r",
                        str(root / "requirements.txt")], check=True)
        t0 = time.perf_counter()
        run = subprocess.run([str(py), "-I", "main_results.py"], cwd=root,
                             capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(run.stdout[-1500:])
        if run.returncode != 0:
            print(run.stderr[-3000:], file=sys.stderr)
            return False
        missing = [f for f in EXPECTED if not (root / "figures" / f).exists()]
        if missing:
            print(f"check FAILED: missing {missing}", file=sys.stderr)
            return False
        print(f"check passed: clean venv, {len(EXPECTED)} outputs, {dt:.0f} s")
        return True


def main(argv: list[str] | None = None) -> int:
    """Build (and by default check) the code ZIP."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "me570_code.zip")
    p.add_argument("--no-check", action="store_true")
    args = p.parse_args(argv)
    z = build(args.out)
    with zipfile.ZipFile(z) as zf:
        n = len(zf.namelist())
    print(f"wrote {z} ({z.stat().st_size / 1e6:.1f} MB, {n} files)")
    return 0 if args.no_check or check(z) else 1


if __name__ == "__main__":
    sys.exit(main())
