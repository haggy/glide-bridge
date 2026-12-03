"""Read and replace script-owned sections of ``demos/README.md``.

Each generator script owns one region, fenced by HTML comments that render invisibly::

    <!-- bag_descriptions.py: begin -->
    ...generated markdown...
    <!-- bag_descriptions.py: end -->

Everything outside the fences is hand-written and never touched.
"""

from __future__ import annotations

import re
from pathlib import Path

README: Path = Path("demos/README.md")


def _fences(owner: str) -> tuple[str, str]:
    """Begin/end comment lines for ``owner`` (the script's file name)."""
    return f"<!-- {owner}: begin -->", f"<!-- {owner}: end -->"


def read_section(owner: str, path: Path = README) -> str:
    """Current text of ``owner``'s region (without the fences); "" if absent."""
    if not path.exists():
        return ""
    begin, end = _fences(owner)
    m = re.search(re.escape(begin) + r"\n(.*?)" + re.escape(end), path.read_text(), re.S)
    return m.group(1) if m else ""


def write_section(owner: str, body: str, path: Path = README) -> None:
    """Replace ``owner``'s region with ``body``, or append it at the end if absent.

    Parameters
    ----------
    owner : str
        Script file name used in the fences, e.g. ``"best_model.py"``.
    body : str
        Markdown for the region; a trailing newline is added if missing.
    path : Path
        README to edit.
    """
    begin, end = _fences(owner)
    block = f"{begin}\n{body.rstrip()}\n{end}"
    text = path.read_text() if path.exists() else ""
    pat = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if pat.search(text):
        text = pat.sub(lambda _: block, text)
    else:
        text = text.rstrip() + ("\n\n" if text.strip() else "") + block + "\n"
    path.write_text(text)
