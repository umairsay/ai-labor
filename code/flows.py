"""Who finds a job and who loses one, following the same people from one CPS month to the next."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import occupations
from analysis import BLUE, GREY, HERE, HIGH, SOFT

COUNTS = ["unemployed", "found", "employed", "lost", "labor_force", "total_unemployed", "job_losers"]


def groups(d, score):
    s = d["occ"].map(score)
    return d.assign(degree=(d["educ"] >= 43).astype(int), under_35=(d["age"] < 35).astype(int),
                    ai=np.select([s >= HIGH, s < HIGH], ["high", "low"], "none"))


def build():
    """Weighted counts by month, degree, age and AI score of the current or last job."""
    score = occupations.load().set_index("occ")["exposure"]
    before, last, rows = None, 0, []
    for f in sorted((HERE / "data" / "months").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["person", "age", "sex", "educ", "status", "weight", "occ", "why",
                                        "year", "month"])
        d = d[d["age"].between(21, 65)]
        year, month = int(d["year"].iloc[0]), int(d["month"].iloc[0])
        by = ["degree", "under_35", "ai"]
        now = groups(d[d["age"].between(22, 64) & d["status"].isin([1, 2, 3, 4])], score)
        out = now["status"].isin([3, 4])
        now = now.assign(labor_force=now["weight"], total_unemployed=now["weight"] * out,
                         job_losers=now["weight"] * (out & (now["why"] == 2)))  # excludes temporary layoffs
        t = now.groupby(by)[COUNTS[4:]].sum()
        if year * 12 + month - last == 1:
            m = before.merge(d[["person", "age", "sex", "status"]], on="person", suffixes=("", "_next"))
            same = (m["sex"] == m["sex_next"]) & (m["age_next"] - m["age"]).between(-1, 2)
            m = groups(m[same & m["age"].between(22, 64)], score)
            out, work = m["status"].isin([3, 4]), m["status"].isin([1, 2])
            m = m.assign(unemployed=m["weight"] * out, found=m["weight"] * (out & m["status_next"].isin([1, 2])),
                         employed=m["weight"] * work, lost=m["weight"] * (work & m["status_next"].isin([3, 4])))
            t = t.join(m.groupby(by)[COUNTS[:4]].sum(), how="outer")
        rows.append(t.reset_index().assign(year=year, month=month))
        before, last = d, year * 12 + month
    return pd.concat(rows)[["year", "month", "degree", "under_35", "ai"] + COUNTS]


def monthly(t):
    s = t.groupby(["year", "month"])[COUNTS].sum(min_count=1)
    out = pd.DataFrame({"finding": s["found"] / s["unemployed"] * 100, "losing": s["lost"] / s["employed"] * 100,
                        "unemployed": s["total_unemployed"] / 1e6,
                        "unemployment rate": s["total_unemployed"] / s["labor_force"] * 100,
                        "job losers": s["job_losers"] / s["labor_force"] * 100})
    before = out["unemployed"].shift(1).where(out["finding"].notna())
    return out.assign(hired=out["finding"] / 100 * before)


def change(s, a=2022, b=2026):
    """Change between two years, comparing the same calendar months, with a 95% interval."""
    d = (s.loc[b] - s.loc[a]).dropna()
    half = stats.t.ppf(.975, len(d) - 1) * d.std() / np.sqrt(len(d))
    return {"from": s.loc[a].mean(), "to": s.loc[b].mean(), "change": d.mean(), "low": d.mean() - half,
            "high": d.mean() + half}


def trend(edge, years, extra=None):
    """Regress the degree edge on time, calendar month effects and any extra variables.

    Newey-West standard errors with six lags. Months are weighted equally.
    """
    e = edge.rename("y").dropna().reset_index()
    if extra is not None:
        e = e.merge(extra.reset_index(), on=["year", "month"])
    e = e[e["year"].isin(years)]
    names = ["per year"] + [c for c in e if c not in ("year", "month", "y")]
    X = np.column_stack([e["year"] + e["month"] / 12, e[names[1:]], pd.get_dummies(e["month"]).to_numpy(float)])
    b = np.linalg.lstsq(X, e["y"], rcond=None)[0]
    u = X * (e["y"].to_numpy() - X @ b)[:, None]
    meat = u.T @ u
    for lag in range(1, 7):
        g = u[lag:].T @ u[:-lag]
        meat += (1 - lag / 7) * (g + g.T)
    inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(inv @ meat @ inv))
    return {n: f"{b[k]:+.2f} [{b[k] - 1.96 * se[k]:+.2f}, {b[k] + 1.96 * se[k]:+.2f}]" for k, n in enumerate(names)}


def lines(ax, series, title, note, top):
    for label, s, colour, offset in series:
        ax.plot(s.index, s, color=colour, lw=3, solid_capstyle="round")
        ax.annotate(f"{label}\n{s.iloc[-1]:.1f}%", (s.index[-1], s.iloc[-1]), xytext=(9, offset), va="center",
                    textcoords="offset points", fontsize=10.5)
    ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=26)
    ax.text(0, 1.04, note, transform=ax.transAxes, color=GREY, fontsize=10)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=True))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xticks([2015, 2018, 2022, 2026])
    ax.grid(axis="y", color="#eeeeee")


def save(fig, name, title, subtitle):
    fig.text(.025, .95, title, fontsize=18, weight="bold", va="top")
    fig.text(.025, .87, subtitle, fontsize=11.5, color=GREY, va="top")
    fig.text(.025, .025, "Source: Census Bureau and BLS, Current Population Survey", fontsize=8.5, color=GREY)
    fig.savefig(HERE / "charts" / name, dpi=160)
    plt.close(fig)


def chart(grads, others):
    year = lambda s: s.groupby("year").mean()
    fig = plt.figure(figsize=(13, 5.6))
    a, b = fig.add_axes([.05, .125, .34, .56]), fig.add_axes([.55, .125, .34, .56])
    lines(a, [("Degree", year(grads["finding"]), BLUE, -13), ("No degree", year(others["finding"]), SOFT, 13)],
          "Finding a job", "% of unemployed people with a job a month later", 34)
    lines(b, [("Degree", year(grads["job losers"]), BLUE, -14), ("No degree", year(others["job losers"]), SOFT, 15)],
          "Unemployed after losing a job", "% of the labor force, not counting temporary layoffs", 3.3)
    save(fig, "6_degrees.png", "Finding and losing a job, with and without a degree",
         "Yearly average, ages 22 to 64. Degree means a bachelor's or higher")


if __name__ == "__main__":
    path = HERE / "data" / "flows.csv"
    if "build" in sys.argv:
        build().round(1).to_csv(path, index=False)
    t = pd.read_csv(path)
    all_, grads, others = monthly(t), monthly(t[t["degree"] == 1]), monthly(t[t["degree"] == 0])
    chart(grads, others)
    rows = {f"{c}, everyone": change(all_[c]) for c in all_}
    rows |= {f"finding, {n} AI jobs": change(monthly(t[t["ai"] == n])["finding"]) for n in ("high", "low")}
    rows |= {f"{c}, {n}": change(g[c]) for c in ("finding", "job losers") for n, g in (("degree", grads), ("no degree", others))}
    rows["job losers, gap"] = change(grads["job losers"] - others["job losers"])
    edge = grads["finding"] - others["finding"]
    rows["degree edge, 2015 to 2026"] = change(edge, 2015, 2026)
    rows["job losers, degree, from 2019"] = change(grads["job losers"], 2019)
    print(pd.DataFrame(rows).T.round(2).to_string())

    calm = [y for y in range(2015, 2027) if y not in (2020, 2021)]
    after = pd.DataFrame({"after ChatGPT": (all_.index.get_level_values("year") >= 2023).astype(float)}, all_.index)
    print("\nDegree edge in job finding, points")
    print(pd.DataFrame({
        "without 2020 and 2021": trend(edge, calm), "all years": trend(edge, range(2015, 2027)),
        "up to 2022": trend(edge, [y for y in calm if y <= 2022]),
        "with a shift after ChatGPT": trend(edge, calm, after),
        "holding unemployment fixed": trend(edge, calm, all_[["unemployment rate"]])}).T.fillna("").to_string())
    for n, k in (("under 35", 1), ("35 and over", 0)):
        a = t[t["under_35"] == k]
        print(n, trend(monthly(a[a["degree"] == 1])["finding"] - monthly(a[a["degree"] == 0])["finding"], calm))
    g = t[t["degree"] == 1]
    gap = monthly(g[g["ai"] == "high"])["finding"] - monthly(g[g["ai"] == "low"])["finding"]
    print("graduates, high minus low AI jobs, 2022 to 2026", {k: round(v, 2) for k, v in change(gap).items()})
    print(pd.DataFrame({f"{c}, {n}": q[c] for c in ("finding", "job losers")
                        for n, q in (("degree", grads), ("no degree", others))}).groupby("year").mean().round(2).T.to_string())
