"""AnyR2V condition construction, training and inference."""

from pathlib import Path
import sys

# Use the bundled, pinned runtime packages even in an existing environment.
_ROOT = Path(__file__).resolve().parents[1]
for _package in ("cosmos-oss", "cosmos-cuda"):
    _path = str(_ROOT / "packages" / _package)
    if _path not in sys.path:
        sys.path.insert(0, _path)
__version__ = "0.3.0"
