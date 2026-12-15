"""OmniBit compiler/runtime extracted from the paper-deadline DepenBit tree.

The research source used top-level imports such as ``from utils import ...``.
Keep that source stable during extraction by exposing this package directory as
an import root. Artifact orchestration lives separately in the top-level
``artifact`` package.
"""

from pathlib import Path
import sys


_PACKAGE_ROOT = str(Path(__file__).resolve().parent)
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)
