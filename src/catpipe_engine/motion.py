"""Controls shared by CUDA minimum-mode and elastic-band optimizers."""
import numpy as np

METHODS = ("fire", "quickmin", "damped", "sd", "lbfgs")


def motion(optimizer, dt, dtmax, damping):
    if optimizer not in METHODS:
        raise ValueError(f"Expected one of {METHODS}")
    if (not np.isfinite([dt, dtmax, damping]).all()
            or not 0 < dt <= dtmax or not 0 <= damping < 2):
        raise ValueError("Expected 0 < dt <= dtmax and 0 <= damping < 2")
    return METHODS.index(optimizer)
