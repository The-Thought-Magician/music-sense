"""music-sense: lets an AI that cannot hear analyze music."""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

__version__ = "0.1.0"
