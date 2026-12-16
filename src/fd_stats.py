"""Shared helpers: fast weighted average precision, stratified bootstrap weights, Holm correction."""
import numpy as np


def ap_prep(y, s):
    o = np.argsort(-s, kind="stable"); ss = s[o]
    ends = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]
    return o, ends


def ap_w(y, o, ends, w):
    yw = y[o] * w[o]; nw = w[o]
    ctp = np.cumsum(yw)[ends]; cn = np.cumsum(nw)[ends]
    tp_g = np.diff(np.r_[0, ctp]); prec = ctp / np.maximum(cn, 1e-12)
    return (tp_g * prec).sum() / ctp[-1]


def weights(y, rng):
    w = np.zeros(len(y)); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    w[pos] = np.bincount(rng.integers(0, len(pos), len(pos)), minlength=len(pos))
    w[neg] = np.bincount(rng.integers(0, len(neg), len(neg)), minlength=len(neg))
    return w


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def ptwo(d):
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
