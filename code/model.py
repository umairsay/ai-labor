"""Weighted fixed-effects regression with clustered standard errors."""
import numpy as np
import pandas as pd
from scipy import stats


def absorb(cols, groups, w, tol=1e-9, rounds=500):
    """Remove fixed effects by repeated weighted demeaning."""
    x = cols.copy()
    codes = [pd.factorize(g)[0] for g in groups]
    totals = [np.bincount(c, w) for c in codes]
    for _ in range(rounds):
        old = x.copy()
        for c, t in zip(codes, totals):
            for k in range(x.shape[1]):
                x[:, k] -= (np.bincount(c, w * x[:, k]) / t)[c]
        if np.abs(x - old).max() < tol:
            break
    return x


def fit(y, X, w, groups, cluster):
    """Weighted least squares. Returns coefficients, covariance and the number of clusters."""
    names = list(X.columns)
    w = np.asarray(w, float) / np.mean(w)
    z = absorb(np.column_stack([y, X.to_numpy(float)]), groups, w)
    yy, XX = z[:, 0], z[:, 1:]
    bread = np.linalg.pinv((XX * w[:, None]).T @ XX)
    b = bread @ (XX * w[:, None]).T @ yy
    score = XX * (w * (yy - XX @ b))[:, None]
    c = pd.factorize(cluster)[0]
    by = np.zeros((c.max() + 1, XX.shape[1]))
    np.add.at(by, c, score)
    g = len(by)
    cov = bread @ (by.T @ by) @ bread * g / (g - 1)
    return pd.Series(b, names), pd.DataFrame(cov, names, names), g


def summary(b, cov, g, name):
    se = np.sqrt(cov.loc[name, name])
    t = stats.t(g - 1)
    return {"effect": b[name], "se": se, "low": b[name] - t.ppf(.975) * se,
            "high": b[name] + t.ppf(.975) * se, "p": 2 * t.sf(abs(b[name] / se)), "clusters": g}
