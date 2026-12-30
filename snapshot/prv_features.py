"""Compute the manuscript's 11 short-window PRV descriptors from valid PPIs."""
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import lombscargle
from scipy.spatial.distance import pdist

FEATURES = ("RMSSD", "SDSD", "pNN50", "SDNN", "LF", "HF", "LF_HF", "SampEn", "ShannonEn", "SD1", "SD2")


def extract(time_s, ppi_ms, interval_index, *, with_vlf=False):
    """Index consecutive physical intervals before excluding invalid cycles."""
    t, x, idx = np.asarray(time_s, float), np.asarray(ppi_ms, float), np.asarray(interval_index, float)
    if (t.ndim != 1 or t.shape != x.shape or t.shape != idx.shape or len(x) < 5 or
            not np.isfinite(t).all() or not np.isfinite(x).all() or np.any(x <= 0) or
            not np.isfinite(idx).all() or np.any(idx != np.floor(idx)) or
            np.any(np.diff(t) <= 0) or np.any(np.diff(idx) <= 0)):
        raise ValueError("Expected positive PPIs with increasing times and interval indices")
    adjacent = np.diff(idx) == 1
    a, b = x[:-1][adjacent], x[1:][adjacent]
    if len(a) < 2:
        raise ValueError("Too few adjacent PPI pairs")
    d = b - a
    sd = np.std(x, ddof=1)
    # Integer milli-Hz ticks include both band boundaries exactly.
    f = np.arange(40, 401) / 1000
    spectrum = lombscargle(t - t[0], x - x.mean(), 2*np.pi*f)
    lf, hf = trapezoid(spectrum[:111], f[:111]), trapezoid(spectrum[110:], f[110:])
    triples = np.lib.stride_tricks.sliding_window_view(x, 3)[adjacent[:-1] & adjacent[1:]]
    if len(triples) >= 2:
        pairs = np.count_nonzero(pdist(triples[:, :2], "chebyshev") <= .2*sd)
        extensions = np.count_nonzero(pdist(triples, "chebyshev") <= .2*sd)
    else:
        pairs = extensions = 0
    entropy = -np.log(extensions/pairs) if pairs and extensions else np.nan
    _, n = np.unique(np.floor(x / 50), return_counts=True)
    p = n/len(x)
    features = [np.sqrt(np.mean(d**2)), np.std(d, ddof=1), np.mean(abs(d)>50), sd, lf, hf,
                lf/hf if hf>0 else np.nan, entropy, -np.sum(p*np.log(p)),
                np.std(d/np.sqrt(2), ddof=1), np.std((a+b)/np.sqrt(2), ddof=1)]
    if with_vlf:
        vf = np.r_[.0033, np.arange(4, 41) / 1000]
        vp = lombscargle(t - t[0], x - x.mean(), 2*np.pi*vf)
        features.append(trapezoid(vp, vf))
    return features
