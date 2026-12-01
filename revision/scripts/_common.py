"""Shared paths and parameter sets for the revision (R1) scripts.

Nothing in data/ or output/ is written by the revision scripts: results go to
revision/results/, figures to revision/figures/.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
ROOT = REV.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"                 # stored data of v1.0.0 (read only)
RES = REV / "results"
FIG = REV / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

import numpy as np  # noqa: E402
from fracdirac import model as md, solvers as sv  # noqa: E402,F401

# Parameter sets, identical to figures/common.py and Table 3 of the manuscript
SET_A = dict(s_p=3.0, g=1.5, T1=40.0, T2=20.0, tau_m=1.0)
XA = (-15.0, 16.0)
NA = 6200
SET_B = dict(s_p=3.7, g=0.65, T1=80.0, T2=45.0, tau_m=1.0)
KAPPA_B = 0.35
XB = (-18.0, 16.0)
NB = 3400
MODELS = (("fixed", "cov"), ("naive", "N1"), ("notransport", "N2"))


def write_text(path, text):
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2) + "\n")


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t
