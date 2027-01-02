"""Where the analysis scripts keep deposits (`rad_data/`) and results (`results/`)."""

import os
from pathlib import Path


def work_dir() -> str:
    """The folder that holds `rad_data/` and `results/`.

    RADCHAIN_WORK if it is set; the `analysis/` folder when radchain runs from a
    clone of its repository; otherwise `radchain-work/` in the current folder, so
    that nothing is written into the installed package."""
    given = os.environ.get("RADCHAIN_WORK")
    if given:
        return os.path.abspath(given)
    top = Path(__file__).resolve().parents[3]
    if (top / "pyproject.toml").exists() and (top / "analysis" / "fetch_data.py").exists():
        return str(top / "analysis")
    return os.path.abspath("radchain-work")
