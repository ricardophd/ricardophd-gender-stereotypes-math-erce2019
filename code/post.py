"""Pools the saved fits. Pooled point estimate: mean of the draws over five plausible values.
Design-adjusted variance = mean sandwich (schools within strata) + (pooled posterior variance
- mean model-based variance), the second part carrying plausible-value, imputation and
variance-parameter uncertainty."""
import os, pickle, glob
import numpy as np
import pandas as pd


def load(fits, tags):
    out = []
    for t in tags:
        p = os.path.join(fits, t + '.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as h:
                out.append(pickle.load(h))
    return out


def pool(rs):
    names = rs[0]['names']
    B = np.concatenate([r['beta'] for r in rs])
    est = B.mean(0)
    post = np.atleast_2d(np.cov(B.T))
    S = np.mean([r['sand'] for r in rs], 0)
    A = np.mean([r['Ainv'] for r in rs], 0)
    extra = post - A
    w, v = np.linalg.eigh((extra + extra.T) / 2)
    V = S + (v * np.clip(w, 0, None)) @ v.T
    return dict(names=names, draws=B, est=est, V=V, theta=np.concatenate([r['theta'] for r in rs]))


def contrast(P, weights):
    c = np.zeros(len(P['names']))
    for k, w in weights.items():
        c[P['names'].index(k)] = w
    m = c @ P['est']
    se = np.sqrt(c @ P['V'] @ c)
    x = P['draws'] @ c
    return dict(est=m, se=se, lo=m - 1.96 * se, hi=m + 1.96 * se,
                crlo=np.quantile(x, .025), crhi=np.quantile(x, .975))


GAPS = {'none': {'girl': 1}, 'girls': {'girl': 1, 'girl:fam_girls': 1}, 'boys': {'girl': 1, 'girl:fam_boys': 1}}


def split_rhat_ess(x):
    h = len(x) // 2
    c = np.array([x[:h], x[h:2 * h]])
    W = c.var(1, ddof=1).mean()
    if W == 0:
        return 1.0, float(len(x))
    B = h * c.mean(1).var(ddof=1)
    rh = np.sqrt(((h - 1) / h * W + B / h) / W)
    y = x - x.mean()
    ac = np.correlate(y, y, 'full')[len(x) - 1:] / (y @ y)
    tau = 1.0
    for k in range(1, len(x) // 2 - 1, 2):
        s = ac[k] + ac[k + 1]
        if s < 0:
            break
        tau += 2 * s
    return rh, len(x) / tau
