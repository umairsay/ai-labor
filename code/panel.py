"""Build the occupation by quarter panel: workers, unemployed and pay."""
from pathlib import Path

import numpy as np
import pandas as pd

import occupations

HERE = Path(__file__).resolve().parents[1]
TOP_PAY = .90  # pay is capped at this percentile each year
SUMS = ["workers", "unemployed", "pay_weight", "pay_total", "people"]


def read(path):
    d = pd.read_parquet(path, columns=["year", "month", "age", "status", "weight", "occ", "earn", "earn_weight"])
    return d[d["age"].between(22, 64) & d["status"].isin([1, 2, 3, 4]) & (d["occ"] > 0)]


def pay_caps(months):
    """90th percentile of weekly pay by year.

    The survey top-coded pay at $2,884.61 until 2023. A fixed cap hides more pay every year, and more
    of it in high-paid jobs, so the cap here moves with the pay distribution.
    """
    d = pd.concat([m.loc[m["status"].isin([1, 2]) & (m["earn"] > 0), ["year", "earn", "earn_weight"]]
                   for m in months]).sort_values("earn")
    rank = d.groupby("year")["earn_weight"].cumsum() / d.groupby("year")["earn_weight"].transform("sum")
    return d[rank >= TOP_PAY].groupby("year")["earn"].first()


def one_month(d, caps):
    d = d.copy()
    working = d["status"].isin([1, 2])  # 3 and 4 are unemployed, coded by last job
    paid = working & (d["earn"] > 0) & (d["earn_weight"] > 0)
    d["workers"] = d["weight"].where(working, 0)
    d["unemployed"] = d["weight"].where(~working, 0)
    d["pay_weight"] = d["earn_weight"].where(paid, 0)
    d["pay_total"] = np.log(d["earn"].clip(50, caps[d["year"].iloc[0]])) * d["pay_weight"]
    d["people"] = 1
    return d.groupby(["year", "month", "occ"])[SUMS].sum().reset_index()


def build():
    months = [read(f) for f in sorted((HERE / "data" / "months").glob("*.parquet"))]
    caps = pay_caps(months)
    m = pd.concat([one_month(d, caps) for d in months])
    m["q"] = m["year"] * 4 + (m["month"] - 1) // 3
    per_quarter = m.groupby("q")["month"].nunique()
    t = m.groupby(["occ", "q"])[SUMS].sum().reset_index().astype({"occ": int})
    for c in ("workers", "unemployed"):
        t[c] /= t["q"].map(per_quarter)
    return t.merge(occupations.load(), on="occ", how="left")


if __name__ == "__main__":
    p = build()
    p.round(4).to_csv(HERE / "data" / "panel.csv", index=False)
    print(f"{len(p):,} rows, {p['people'].sum():,.0f} survey responses, "
          f"{p.loc[p['exposure'].notna(), 'workers'].sum() / p['workers'].sum():.0%} of workers have an AI score")
