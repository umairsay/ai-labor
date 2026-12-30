"""Synthetic difference-in-differences (Arkhangelsky, Athey, Hirshberg, Imbens and Wager, 2021).

Control jobs are weighted to match the treated jobs' path before treatment, and pre-treatment
years are weighted to match the control jobs' later average.
"""
import numpy as np


def simplex_fit(A, b, ridge, steps=1500):
    """Non-negative weights summing to one that minimize |A w - b|^2 + ridge |w|^2, with an intercept."""
    A, b = A - A.mean(axis=0), b - b.mean()
    w = np.full(A.shape[1], 1 / A.shape[1])
    fitted = A @ w
    for _ in range(steps):  # Frank-Wolfe
        grad = A.T @ (fitted - b) + ridge * w
        i = grad.argmin()
        move, d = A[:, i] - fitted, -w.copy()
        d[i] += 1
        bottom = move @ move + ridge * d @ d
        size = np.clip(-(grad @ d) / bottom, 0, 1) if bottom > 0 else 0
        if size == 0:
            break
        w, fitted = w + size * d, fitted + size * move
    return w


def estimate(Y, treated, before):
    """Y is occupations x years. treated and before are boolean masks."""
    control, heavy = Y[~treated], Y[treated].mean(axis=0)
    noise = np.diff(control[:, before], axis=1).std()
    zeta = (treated.sum() * (~before).sum()) ** .25 * noise
    jobs = simplex_fit(control[:, before].T, heavy[before], zeta ** 2 * before.sum())
    years = simplex_fit(control[:, before], control[:, ~before].mean(axis=1),
                        (1e-6 * noise) ** 2 * len(control))
    gap = heavy - jobs @ control
    return gap[~before].mean() - years @ gap[before]


def sdid(Y, treated, before, draws=300, seed=1):
    """Effect with a 95% interval from placebo standard errors."""
    rng = np.random.default_rng(seed)
    effect = estimate(Y, treated, before)
    control = Y[~treated]
    fake = []
    for _ in range(draws):
        pick = np.zeros(len(control), bool)
        pick[rng.choice(len(control), treated.sum(), replace=False)] = True
        fake.append(estimate(control, pick, before))
    se = np.std(fake)
    return {"effect": effect, "low": effect - 1.96 * se, "high": effect + 1.96 * se, "n": len(Y)}
