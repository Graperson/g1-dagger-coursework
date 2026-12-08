"""Expert-independent selection score and empirical threshold calibration."""
from __future__ import annotations

import math
import numpy as np

from src.metrics import joint_error_per_step


def score(q_ref, q_actual):
    """One RMS joint-angle error (rad) per pre-action state."""
    return joint_error_per_step(q_ref, q_actual)


def _errors(values):
    errors = np.asarray(values, dtype=np.float64)
    if errors.ndim != 1 or not errors.size or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError('Expected a nonempty vector of finite nonnegative errors')
    return errors


def query_mask(errors, threshold_rad):
    """Strictly above threshold; the expert is not needed to compute the mask."""
    errors = _errors(errors)
    if not math.isfinite(threshold_rad) or threshold_rad < 0:
        raise ValueError('Threshold must be finite and nonnegative')
    return errors > threshold_rad


def empirical_threshold(errors, quantile):
    """Nearest-rank empirical quantile, conservative with ties for strict >."""
    errors = _errors(errors)
    if not math.isfinite(quantile) or not 0 < quantile < 1:
        raise ValueError('Quantile must be strictly between zero and one')
    index = math.ceil(quantile * errors.size) - 1
    return float(np.partition(errors, index)[index])
