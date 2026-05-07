"""Test import hygiene.

The tests directory contains historical helper copies named like production
modules.  Keep the project root first so tests exercise the real app code.
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
project_root_text = str(PROJECT_ROOT)
if sys.path[0] != project_root_text:
    sys.path = [path for path in sys.path if path != project_root_text]
    sys.path.insert(0, project_root_text)
