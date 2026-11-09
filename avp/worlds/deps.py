"""What the world tools need beyond sim/household/.venv: shapely and ezdxf, in a folder of their own so the shared venv stays as it is.

    uv pip install --python sim/household/.venv/bin/python --target ~/.cache/r1ai/avp_worlds/_deps --no-deps shapely ezdxf pyparsing typing_extensions fonttools

Where worlds and their sources live: FORMAT.md. Company names and paths are only ever in sources.json, on this machine.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CACHE = Path(os.environ.get("R1AI_WORLDS", Path.home() / ".cache/r1ai/avp_worlds"))
DEPS = CACHE / "_deps"
SRC = CACHE / "_src"
PREVIEWS = CACHE / "_previews"
ROOT = Path(__file__).resolve().parents[2]


def ready():
    if str(DEPS) not in sys.path:
        sys.path.insert(0, str(DEPS))
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)


def sources() -> dict:
    """World id -> name and source files. Local only: a clone has none of this, and the tools say so."""
    path = CACHE / "sources.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: it names this machine's floor plans and never leaves it.")
    return json.loads(path.read_text())
