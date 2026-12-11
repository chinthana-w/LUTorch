import pickle
from pathlib import Path

# This module is LUTorch/ref/lut_loader.py. The table lives at <repo>/data/mapped_lut.pkl
# and is resolved from this file so callers do not depend on the working directory.
DEFAULT_LUT = Path(__file__).resolve().parents[2] / "data" / "mapped_lut.pkl"


def load_lut(filename=None):
    path = DEFAULT_LUT if filename is None else Path(filename)
    with path.open("rb") as f:
        return pickle.load(f)
