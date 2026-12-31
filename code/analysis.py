"""Diff-in-diff estimates of AI exposure on jobs, pay and unemployment. Writes charts/ and results.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from model import absorb, fit, summary
from synthetic import sdid

HERE = Path(__file__).resolve().parents[1]
HIGH = 20   # AI score (percent) that counts as using AI a lot
STEP = 30   # effects are reported per 30 points of AI score


def quarter(year, q):
    return year * 4 + q - 1


CHATGPT = quarter(2023, 1)  # first full quarter after the 30 Nov 2022 release
DESK = ["11", "13", "15", "17", "19", "21", "23", "25", "27", "29", "41", "43"]
OUTCOMES = {  # column: (weight, title, unit)
    "jobs": ("size", "Jobs", "%"),
    "pay": ("pay_weight", "Pay", "%"),
    "unemployment": ("labor", "Unemployment", " pts")}


def prepare(p, score="exposure"):
    p = p.rename(columns={"pay": "typical_pay"})
    p = p[p[score].notna() & (p["workers"] > 0)].copy()
    p["score"] = p[score]
    p["labor"] = p["workers"] + p["unemployed"]
    p["size"] = p.groupby("occ")["workers"].transform("mean")
    p["jobs"] = np.log(p["workers"]) * 100
    p["pay"] = p["pay_total"] / p["pay_weight"].where(p["pay_weight"] > 0) * 100
    p["unemployment"] = p["unemployed"] / p["labor"] * 100
    p["x"] = p[score] / STEP
    p["log_pay"] = np.log(p["typical_pay"])
    p["year"] = p["q"] // 4
    p["field_q"] = p["field"] + "|" + p["q"].astype(str)
    p["desk_q"] = p["field"].isin(DESK).astype(str) + "|" + p["q"].astype(str)
    return p


def load():
    p = prepare(pd.read_csv(HERE / "data" / "panel.csv", dtype={"field": str}))
    return p[p["q"] >= quarter(2021, 1)], p[p["stable"]]  # long panel: codes unchanged since 2015


def usable(d, y):
    w = OUTCOMES[y][0]
    return d[d[y].notna() & (d[w] > 0)], w


# estimates

def before_after(d, y, start=CHATGPT, within="q", controls=()):
    """Change after `start` in a job with an AI score 30 points higher."""
    d, w = usable(d, y)
    X = pd.DataFrame({"effect": d["x"] * (d["q"] >= start)})
    for c in controls:  # control x quarter
        for t in sorted(d["q"].unique())[1:]:
            X[f"{c}{t}"] = d[c] * (d["q"] == t)
    return summary(*fit(d[y].to_numpy(), X, d[w], [d["occ"], d[within]], d["occ"]), "effect")


def by_year(d, y):
    """Event study by year, relative to the 2015-2022 average. Also returns the pre-trend p-value."""
    d, w = usable(d, y)
    years = sorted(d["year"].unique())
    X = pd.DataFrame({t: d["x"] * (d["year"] == t) for t in years if t != 2022})
    b, cov, g = fit(d[y].to_numpy(), X, d[w], [d["occ"], d["q"]], d["occ"])
    early = [t for t in years if t < 2022]
    wald = b[early] @ np.linalg.pinv(cov.loc[early, early]) @ b[early] / len(early)
    b, cov = b.reindex(years, fill_value=0), cov.reindex(index=years, columns=years, fill_value=0)
    before = np.array([t <= 2022 for t in years])
    center = np.eye(len(years)) - before / before.sum()
    b, cov = pd.Series(center @ b, years), pd.DataFrame(center @ cov.to_numpy() @ center.T, years, years)
    table = pd.DataFrame({t: summary(b, cov, g, t) for t in years}).T
    return table, stats.f.sf(wald, len(early), g - 1)


def synthetic_did(d, y, smallest=50_000):
    """Synthetic diff-in-diff on yearly data from 2015."""
    d, w = usable(d[d["size"] >= smallest], y)
    yearly = d.assign(v=d[y] * d[w]).groupby(["occ", "year"])[["v", w]].sum()
    Y = (yearly["v"] / yearly[w]).unstack().dropna()
    heavy = d.groupby("occ")["exposure"].first().loc[Y.index].to_numpy() >= HIGH
    return sdid(Y.to_numpy(), heavy, np.array(Y.columns) <= 2022)


def checks(recent, long, y):
    paid = recent.dropna(subset=["log_pay"])
    runs = {
        "Main estimate": (recent, {}),
        "Starting in 2015": (long, {}),
        "Without 2020 and 2021": (long[~long["year"].isin([2020, 2021])], {}),
        "Without computer jobs": (recent[recent["field"] != "15"], {}),
        "Pay and education controls": (paid, {"controls": ("degree", "log_pay")}),
        "Desk jobs only": (recent, {"within": "desk_q"}),
        "Within field": (recent, {"within": "field_q"})}
    t = pd.DataFrame({name: before_after(d, y, **how) for name, (d, how) in runs.items()}).T
    t.loc["Synthetic diff-in-diff"] = pd.Series(synthetic_did(long, y))
    t.loc["Placebo date, 2018"] = pd.Series(
        before_after(long[long["q"] < quarter(2020, 1)], y, start=quarter(2018, 1)))
    return t


def other_scores():
    """The main estimate with AI scores that do not depend on recent use, per standard deviation."""
    everyone = pd.read_csv(HERE / "data" / "panel.csv", dtype={"field": str})
    extra = pd.read_csv(HERE / "data" / "other_scores.csv")
    rows = {}
    for name, column in (("Anthropic, 2026", "exposure"), ("AIOE, 2021", "aioe_2021"), ("GPT exposure, 2023", "gpt_2023")):
        d = prepare(everyone.merge(extra, on="occ"), column)
        one = d.groupby("occ")[["score", "size"]].first()
        mean = np.average(one["score"], weights=one["size"])
        d["x"] = (d["score"] - mean) / np.sqrt(np.average((one["score"] - mean) ** 2, weights=one["size"]))
        recent, early = d[d["q"] >= quarter(2021, 1)], d[d["stable"] & (d["q"] < quarter(2020, 1))]
        for y in OUTCOMES:
            for label, r in (("main", before_after(recent, y)), ("placebo 2018", before_after(early, y, quarter(2018, 1)))):
                rows[name, y, label] = {k: r[k] for k in ("effect", "low", "high")}
    return pd.DataFrame(rows).T


def by_dose(d, y):
    """Change after ChatGPT by level of AI score, against jobs with a score of zero."""
    d, w = usable(d, y)
    level = pd.cut(d["exposure"], [-1, 0, 10, 30, 100], labels=["0", "0 to 10", "10 to 30", "over 30"])
    X = pd.DataFrame({k: (level == k) * (d["q"] >= CHATGPT) * 1.0 for k in level.cat.categories[1:]})
    out = fit(d[y].to_numpy(), X, d[w], [d["occ"], d["q"]], d["occ"])
    return pd.DataFrame({k: summary(*out, k) for k in X}).T[["effect", "low", "high"]]


def shuffle_test(d, y, draws=1000, seed=1):
    """Permutation p-value: reassign AI scores across occupations and re-estimate."""
    d, wt = usable(d, y)
    rng, w = np.random.default_rng(seed), (d[wt] / d[wt].mean()).to_numpy()
    after, groups = (d["q"] >= CHATGPT).to_numpy(float), [d["occ"], d["q"]]
    target = absorb(d[[y]].to_numpy(), groups, w)[:, 0]
    code, occs = pd.factorize(d["occ"])
    x = d.groupby("occ")["x"].first().loc[occs].to_numpy()
    b = []
    for part in np.array_split(np.column_stack([x] + [rng.permutation(x) for _ in range(draws)]), 20, axis=1):
        z = absorb(part[code] * after[:, None], groups, w, tol=1e-5)
        b.append((w[:, None] * z * target[:, None]).sum(0) / (w[:, None] * z ** 2).sum(0))
    b = np.concatenate(b)
    return np.mean(np.abs(b[1:]) >= abs(b[0]))


def holm(p):
    """Holm-adjusted p-values."""
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(np.sort(p) * np.arange(len(p), 0, -1)).clip(max=1)
    out = np.empty(len(p))
    out[order] = adjusted
    return out


# charts

INK, GREY, LINE, BLUE, SOFT = "#191919", "#666666", "#c2c2c2", "#257de0", "#a8a8a8"
SOURCE = "Source: Census Bureau and BLS, Current Population Survey; Anthropic Economic Index"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.edgecolor": LINE,
    "axes.labelcolor": GREY, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.major.size": 0, "ytick.major.size": 0})


def three_panels(height, left, width, gap, top, bottom):
    fig = plt.figure(figsize=(13, height))
    axes = [fig.add_axes([left + i * (width + gap), bottom / height, width, 1 - (top + bottom) / height])
            for i in range(3)]
    return fig, axes


def finish(fig, name, title, subtitle):
    h = fig.get_figheight()
    fig.text(.025, 1 - .28 / h, title, fontsize=18, weight="bold", va="top")
    fig.text(.025, 1 - .72 / h, subtitle, fontsize=11.5, color=GREY, va="top", linespacing=1.4)
    fig.text(.025, .14 / h, SOURCE, fontsize=8.5, color=GREY)
    fig.savefig(HERE / "charts" / name, dpi=160)
    plt.close(fig)


def raw(d):
    """Unadjusted yearly series for high and low AI jobs."""
    d = d.assign(group=np.where(d["exposure"] >= HIGH, "heavy", "other"))
    t = d.groupby(["year", "group"])[["workers", "unemployed", "labor", "pay_total", "pay_weight"]].sum()
    quarters = d.groupby("year")["q"].nunique()
    jobs = t["workers"].div(quarters, level=0).unstack()
    pay = np.exp(t["pay_total"] / t["pay_weight"]).unstack()
    return {"jobs": jobs / jobs.loc[2022] * 100, "pay": pay / pay.loc[2022] * 100,
            "unemployment": (t["unemployed"] / t["labor"] * 100).unstack()}


def chart_raw(tables):
    fig, axes = three_panels(5.9, .055, .27, .055, 1.95, .75)
    notes = ("2022 = 100", "Typical weekly pay, 2022 = 100", "% of workers, by current or last job")
    for ax, (y, t), note in zip(axes, tables.items(), notes):
        for col, colour in (("other", SOFT), ("heavy", BLUE)):
            ax.plot(t.index, t[col], color=colour, lw=3, solid_capstyle="round")
        ax.axvline(2022.92, color=GREY, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.set_title(OUTCOMES[y][1], loc="left", fontsize=14, weight="bold", pad=26)
        ax.text(0, 1.035, note, transform=ax.transAxes, color=GREY, fontsize=10)
        ax.set_xticks([2015, 2018, 2022, 2026])
        ax.grid(axis="y", color="#eeeeee")
        ax.margins(y=.12)
    axes[0].text(2022.75, axes[0].get_ylim()[0] + .4, "ChatGPT", color=GREY, ha="right", fontsize=10)
    fig.legend([plt.Line2D([], [], color=c, lw=3) for c in (BLUE, SOFT)],
               ["Jobs that use AI a lot", "Other jobs"], ncol=2, frameon=False, loc="upper left",
               bbox_to_anchor=(.018, 1 - .98 / 5.9), fontsize=11.5)
    finish(fig, "2_outcomes.png", "Jobs, pay and unemployment, before and after ChatGPT",
           "Workers aged 22 to 64, in occupations whose survey code did not change in 2020 (62% of workers)")


def chart_years(tables):
    fig, axes = three_panels(5.7, .055, .27, .055, 1.95, .75)
    for ax, (y, t) in zip(axes, tables.items()):
        t, unit = t.astype(float), OUTCOMES[y][2]
        colour = np.where(t.index > 2022, BLUE, SOFT)
        ax.axhline(0, color=LINE, lw=1)
        ax.vlines(t.index, t["low"], t["high"], color=colour, lw=3, alpha=.45)
        ax.scatter(t.index, t["effect"], s=60, color=colour, ec="white", lw=1.2, zorder=3)
        ax.axvline(2022.5, color=GREY, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.set_title(OUTCOMES[y][1], loc="left", fontsize=14, weight="bold", pad=12)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_formatter(lambda v, _, u=unit: f"{v:+g}{u}" if abs(v) > 1e-9 else "0")
        ax.set_xticks([2015, 2018, 2022, 2026])
        ax.grid(axis="y", color="#eeeeee")
    finish(fig, "3_by_year.png", "Difference between high and low AI jobs, by year",
           f"Compared with the 2015 to 2022 average, for a job with an AI score {STEP} points higher.\n"
           "Bars are 95% confidence intervals. Dashed line: ChatGPT release")


def chart_checks(tables):
    fig, axes = three_panels(6.6, .215, .22, .045, 1.95, .85)
    for i, (ax, (y, t)) in enumerate(zip(axes, tables.items())):
        t, unit = t[["effect", "low", "high"]].astype(float).iloc[::-1], OUTCOMES[y][2]
        rows = np.arange(len(t))
        clear = (t["low"] > 0) | (t["high"] < 0)
        colour = np.where(clear, BLUE, SOFT)
        ax.axvline(0, color=LINE, lw=1.2)
        ax.hlines(rows, t["low"], t["high"], color=colour, lw=3.5, alpha=.45)
        ax.scatter(t["effect"], rows, s=75, color=colour, ec="white", lw=1.2, zorder=3)
        reach = max(t["high"].max(), -t["low"].min()) * 1.1
        ax.set_xlim(-reach, reach)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4, symmetric=True))
        ax.xaxis.set_major_formatter(lambda v, _, u=unit: f"{v:+g}{u}" if abs(v) > 1e-9 else "0")
        ax.set_yticks(rows, t.index if i == 0 else [], fontsize=11.5, color=INK)
        ax.set_title(OUTCOMES[y][1], loc="left", fontsize=14, weight="bold", pad=12)
        ax.grid(axis="x", color="#eeeeee")
    finish(fig, "4_checks.png", "Estimated effect under different specifications",
           f"Change after ChatGPT for a job with an AI score {STEP} points higher.\n"
           "Bars are 95% confidence intervals. Blue: interval excludes zero")


if __name__ == "__main__":
    recent, long = load()
    (HERE / "charts").mkdir(exist_ok=True)
    tests = {y: checks(recent, long, y) for y in OUTCOMES}
    yearly = {y: by_year(long, y) for y in OUTCOMES}
    chart_raw(raw(long))
    chart_years({y: t for y, (t, _) in yearly.items()})
    chart_checks(tests)

    main = pd.DataFrame({y: t.loc["Main estimate"] for y, t in tests.items()}).T
    main["p, Holm"] = holm(main["p"].to_numpy(float))
    main["p, permutation"] = [shuffle_test(recent, y) for y in OUTCOMES]
    main["detectable, 80% power"] = 2.8 * main["se"]  # 1.96 + 0.84
    main["p, pre-trend"] = [p for _, p in yearly.values()]
    print(f"A job with an AI score {STEP} points higher, after ChatGPT\n{main.astype(float).round(3).to_string()}")
    for y in OUTCOMES:
        print(f"\n{y}\n{tests[y].astype(float).round(2).to_string()}\n{yearly[y][0].astype(float).round(2).to_string()}")
    for y in OUTCOMES:
        print(f"\n{y}, by level of AI score\n{by_dose(recent, y).astype(float).round(1).to_string()}")
    print(f"\nOther AI scores, per standard deviation\n{other_scores().astype(float).round(2).to_string()}")
    for y, t in raw(long).items():
        print(f"\nraw {y}\n{t.round(1).T.to_string()}")
    pd.concat({f"{y}, {k}": t.rename(index=str) for y in OUTCOMES
               for k, t in (("checks", tests[y]), ("by year", yearly[y][0]))})\
        .astype(float).round(4).to_csv(HERE / "results.csv", index_label=["table", "row"])
