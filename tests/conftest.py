import sys
from pathlib import Path

# The checks in tools/ are scripts; the tests reuse them.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
