"""Isolated v4 studies. Local inputs from v3 are read only."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path(os.environ.get("V3_INPUT_ROOT", ROOT.parent / "research")).resolve()
ORAL = ARCHIVE / ".bench/oral"
NEW = ROOT / ".bench/oral"
RUN = ROOT / "runs/v4"
REPORT = ROOT / "results/v4"
