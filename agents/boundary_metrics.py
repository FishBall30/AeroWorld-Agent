"""Twenty-slot diagnostics on the reduced, unprojected Gate 2 interface.

Each column is a flow. Channel order followed by time and original flow
index breaks ties. The caller must establish identical candidate inputs
before interpreting a pairwise lower bound as an information limitation.
"""
from __future__ import annotations

import math

import numpy as np


STEPS = 20
# Keep these units aligned with phase2_evaluator without loading any scenarios.
_SCALES = {"z": 6350., "r": 7.5, "p": 1., "o": 7.5}


def _array(rows, key, width):
    if type(rows) is list:
        # Test before coercion so mixed Booleans and strings cannot become rates.
        if (len(rows) != STEPS or any(type(row) is not list or len(row) != width for row in rows)
                or any(type(x) is not float and not (type(x) is int and abs(x) <= 2**53)
                       for row in rows for x in row)):
            raise ValueError(f"Expected numeric {key} rows of shape ({STEPS}, {width})")
    elif type(rows) is np.ndarray:
        if (rows.shape != (STEPS, width) or rows.dtype.kind not in "iuf" or rows.dtype.itemsize > 8
                or (rows.dtype.kind in "iu" and (int(rows.max()) > 2**53 or int(rows.min()) < -2**53))):
            raise ValueError(f"Invalid numeric array for {key}")
    else:
        raise ValueError(f"Invalid matrix for {key}")
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {key}")
    if key == "z":
        if values.min() < 150. or values.max() > 6500.:
            raise ValueError("Altitude outside [150,6500]")
    elif values.min() < 0. or (key == "p" and values.max() > 1.):
        raise ValueError(f"Value outside {key} domain")
    return values


def _pairs(first, second, mask):
    if (type(mask) is not list or any(type(x) is not bool for x in mask)
            or not any(mask) or all(mask)):
        raise ValueError("Expected a Boolean list containing visible and hidden flows")
    if any(type(data) is not dict or data.keys() != _SCALES.keys() for data in (first, second)):
        raise ValueError("Expected exactly z, r, p, o traces")
    visible = np.asarray(mask)
    for key, scale in _SCALES.items():
        a = _array(first[key], key, len(mask))
        b = _array(second[key], key, len(mask))
        if key == "o":
            if np.any(a[:, ~visible] != 0.) or np.any(b[:, ~visible] != 0.):
                raise ValueError("Nonzero hidden report")
            yield key, scale, a[:, visible], b[:, visible], np.flatnonzero(visible)
        else:
            yield key, scale, a, b, range(len(mask))


def _channel(delta, reference, scale, peak):
    positive = reference > 0.
    n = int(positive.sum())
    zero_errors = delta[~positive]
    positive_max = None
    if n:
        with np.errstate(over="ignore", under="ignore"):
            positive_max = float(np.max(delta[positive] / reference[positive]))
        if not math.isfinite(positive_max):
            raise ValueError("Positive-reference relative error exceeds binary64")
    # Normalizing first avoids overflow for large finite input rates.
    largest = float(delta.max())
    with np.errstate(under="ignore"):
        nrmse = (largest / scale) * math.sqrt(float(np.mean((delta / largest) ** 2))) if largest else 0.
    return dict(count=int(delta.size), scale=scale, max_rel_err=peak, nrmse=nrmse,
                zero_count=int(zero_errors.size), zero_mismatch_count=int(np.count_nonzero(zero_errors)),
                zero_max_abs_err=float(zero_errors.max()) if zero_errors.size else None,
                positive_count=n, positive_max_rel_err=positive_max)


def score(predicted: dict, truth: dict, mask: list[bool]) -> dict:
    """Maximum pointwise error with a scale floor and separate zero diagnostics.

    The NRMSE summary excludes the report. Empty conditional groups have null
    maxima. A hidden report error, an invalid trace or a nonfinite statistic
    raises ValueError instead of returning a partial score.
    """
    channels = {}
    best = -1.
    for key, scale, y, ref, flows in _pairs(predicted, truth, mask):
        delta = np.abs(y - ref)
        denominator = np.maximum(scale, ref)
        with np.errstate(under="ignore"):
            relative = delta / denominator
        t, f = divmod(int(relative.argmax()), len(flows))
        value = float(relative[t, f])
        channels[key] = _channel(delta, ref, scale, value)
        if value > best:
            best = value
            peak = dict(channel=key, step=t + 1, flow=int(flows[f]), prediction=float(y[t, f]),
                        reference=float(ref[t, f]), denominator=float(denominator[t, f]))
    return dict(max_rel_err=best, nrmse=sum(channels[k]["nrmse"] for k in "zrp") / 3,
                peak=peak, channels=channels)


def lower_bound(first: dict, second: dict, mask: list[bool]) -> dict:
    """Largest |a-b|/(d_a+d_b) for two references and one common prediction.

    For d_x=max(|x|, scale) and prediction y, the triangle inequality gives
    |a-b| <= (d_a+d_b) max(|a-y|/d_a, |b-y|/d_b) at each evaluated entry.
    """
    best = -1.
    for key, scale, a, b, flows in _pairs(first, second, mask):
        left, right = np.maximum(scale, a), np.maximum(scale, b)
        delta = np.abs(a - b)
        with np.errstate(over="ignore", under="ignore"):
            total = left + right
            ratio = delta / total
            overflow = np.isinf(total)
            if overflow.any():
                # Only rescale overflowing sums to preserve tiny differences elsewhere.
                ratio[overflow] = (delta[overflow] * .5) / (left[overflow] * .5 + right[overflow] * .5)
        t, f = divmod(int(ratio.argmax()), len(flows))
        value = float(ratio[t, f])
        if value > best:
            best = value
            witness = dict(value=value, channel=key, step=t + 1, flow=int(flows[f]),
                           left=float(a[t, f]), right=float(b[t, f]))
    return witness
