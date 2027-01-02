"""Every analysis script and Geant4 script at least parses: no test imports them
otherwise, and a syntax error once shipped in rad_apply_perase.py unnoticed."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [p for d in (ROOT / "analysis", ROOT / "src" / "radchain" / "analysis", ROOT / "src" / "radchain" / "geant4")
           for p in sorted(d.glob("*.py"))]


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: f"{p.parent.parent.name}-{p.name}")
def test_script_parses(path):
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
