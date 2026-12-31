"""Indeed job postings by field, and how they line up with AI scores.

    python postings.py                 charts and estimates from data/
    python postings.py build FOLDER    rebuild data/ from local copies of the source repositories
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import occupations
from analysis import BLUE, GREY, HERE, INK, LINE, SOFT
from model import fit, summary

# Indeed fields matched to occupation codes. Industrial engineering has no separate survey code.
FIELDS = {
    "Accounting": ["13-2"],
    "Administrative Assistance": ["43-6", "43-4171", "43-9"],
    "Architecture": ["17-10", "27-1025"],
    "Arts & Entertainment": ["27-1", "27-2"],
    "Aviation": ["53-2", "49-3011"],
    "Banking & Finance": ["13-205", "13-207", "43-307", "41-3031"],
    "Beauty & Wellness": ["39-5"],
    "Childcare": ["39-9011", "25-201"],
    "Civil Engineering": ["17-2051", "17-2081", "17-2111"],
    "Cleaning & Sanitation": ["37-2", "37-1011"],
    "Community & Social Service": ["21-1"],
    "Construction": ["47-"],
    "Customer Service": ["43-4051", "43-4081"],
    "Data & Analytics": ["15-205", "15-203", "13-1161", "15-1242", "15-1243"],
    "Dental": ["29-1021", "29-1292", "31-9091"],
    "Driving": ["53-3"],
    "Education & Instruction": ["25-"],
    "Electrical Engineering": ["17-207"],
    "Food Preparation & Service": ["35-"],
    "Hospitality & Tourism": ["39-6", "39-7", "43-4081"],
    "Human Resources": ["13-107", "11-3121", "13-114", "13-1151"],
    "IT Infrastructure, Operations & Support": ["15-1232", "15-1231", "15-1244", "15-1212"],
    "IT Systems & Solutions": ["15-1211", "15-1241", "11-3021"],
    "Installation & Maintenance": ["49-"],
    "Insurance": ["41-3021", "13-2053", "13-1031"],
    "Legal": ["23-", "13-1041"],
    "Loading & Stocking": ["53-706", "53-705"],
    "Logistic Support": ["13-1081", "43-5"],
    "Management": ["11-1021", "11-9051"],
    "Marketing": ["13-1161", "11-2021", "11-2011"],
    "Mechanical Engineering": ["17-2141"],
    "Media & Communications": ["27-3", "27-4"],
    "Medical Information": ["29-2072", "43-6013"],
    "Medical Technician": ["31-9092", "29-20", "31-9097"],
    "Nursing": ["29-1141", "29-2061", "29-117"],
    "Personal Care & Home Health": ["31-1"],
    "Pharmacy": ["29-1051", "29-2052", "31-9095"],
    "Physicians & Surgeons": ["29-12", "29-1041"],
    "Production & Manufacturing": ["51-"],
    "Project Management": ["13-1082"],
    "Retail": ["41-2", "41-1011"],
    "Sales": ["41-4", "41-3", "41-9"],
    "Scientific Research & Development": ["19-1", "19-2", "19-4"],
    "Security & Public Safety": ["33-"],
    "Social Science": ["19-3"],
    "Software Development": ["15-1252", "15-1253", "15-1254", "15-1255", "15-1251"],
    "Sports": ["27-202", "39-9031"],
    "Therapy": ["29-112", "21-1013", "29-1122", "29-1123"],
    "Veterinary": ["29-1131", "29-2056", "31-9096"],
}
TECH = ["Data & Analytics", "IT Infrastructure, Operations & Support", "IT Systems & Solutions", "Software Development"]
SCORES = ["exposure", "aioe_2021", "gpt_2023", "degree"]
SOURCE = "Source: Indeed Hiring Lab job postings index (CC BY 4.0); Anthropic Economic Index; Current Population Survey"


def quarter(year, q):
    return year * 4 + q - 1


def lookup(table, soc, older):
    """Average score of the matching codes, falling back on the 2010 codes for occupations that changed."""
    def match(s):
        for stem in (s.rstrip("X"), s.rstrip("X").rstrip("0"), s[:6]):
            hit = table[table.index.str.startswith(stem)] if len(stem) >= 5 else table.iloc[:0]
            if len(hit):
                return hit.mean()
        return np.nan
    v = match(soc)
    old = [match(s) for s in older.get(soc, []) if s[2:3] == "-"]
    return v if v == v or not old else np.nanmean(old)


def build(folder):
    """Expects clones of AIOE-Data/AIOE, openai/GPTs-are-GPTs and hiring-lab/job_postings_tracker."""
    aioe = pd.read_excel(folder / "AIOE/AIOE_DataAppendix.xlsx", sheet_name="Appendix A").set_index("SOC Code")["AIOE"]
    gpt = pd.read_csv(folder / "GPTs-are-GPTs/data/occ_level.csv")
    gpt = gpt.groupby(gpt["O*NET-SOC Code"].str[:7])["human_rating_beta"].mean()
    cross = pd.read_excel(HERE / "data/occupation_codes.xlsx", sheet_name="2010 to 2018 Crosswalk ", header=None,
                          dtype=str, skiprows=4).iloc[:, :6].apply(lambda c: c.str.strip()).ffill()
    older = cross.groupby(3)[0].unique().to_dict()
    jobs = occupations.load()
    jobs["aioe_2021"] = [lookup(aioe, s, older) for s in jobs["soc"]]
    jobs["gpt_2023"] = [lookup(gpt, s, older) for s in jobs["soc"]]
    jobs[["occ", "aioe_2021", "gpt_2023"]].round(4).to_csv(HERE / "data/other_scores.csv", index=False)

    people = pd.concat([pd.read_parquet(f, columns=["occ", "status", "weight", "educ", "age"])
                        for f in sorted((HERE / "data/months").glob("2022-*.parquet"))])
    people = people[people["status"].isin([1, 2]) & people["age"].between(22, 64)]
    size = people.groupby("occ")["weight"].sum() / 12
    grads = people[people["educ"] >= 43].groupby("occ")["weight"].sum() / 12
    jobs["workers"], jobs["grads"] = jobs["occ"].map(size), jobs["occ"].map(grads).fillna(0)
    rows = {}
    for name, codes in FIELDS.items():
        d = jobs[jobs["soc"].str.startswith(tuple(codes)) & jobs["workers"].notna()]
        row = {"workers": d["workers"].sum(), "degree": d["grads"].sum() / d["workers"].sum() * 100}
        for s in SCORES[:3]:
            k = d[d[s].notna()]
            row[s] = np.average(k[s], weights=k["workers"]) if len(k) else np.nan
        rows[name] = row
    pd.DataFrame(rows).T.rename_axis("field").round(4).to_csv(HERE / "data/fields.csv")

    p = pd.read_csv(folder / "job_postings_tracker/US/job_postings_by_sector_US.csv", parse_dates=["date"])
    p = p[p["variable"] == "total postings"]
    m = p.groupby(["display_name", p["date"].dt.year.rename("year"), p["date"].dt.month.rename("month")])[
        "indeed_job_postings_index"].mean().round(2).reset_index()
    m.columns = ["field", "year", "month", "index"]
    m.to_csv(HERE / "data/postings.csv", index=False)


def load():
    fields = pd.read_csv(HERE / "data/fields.csv", index_col="field").dropna(subset=["exposure"])
    z = (fields[SCORES] - fields[SCORES].mean()) / fields[SCORES].std()
    p = pd.read_csv(HERE / "data/postings.csv")
    p["q"] = p["year"] * 4 + (p["month"] - 1) // 3
    p.loc[(p["year"] == 2020) & (p["month"] == 2), "q"] = quarter(2019, 4)  # the pre-covid base month
    p = p.groupby(["field", "q"])["index"].mean().reset_index().merge(z, left_on="field", right_index=True)
    p["y"], p["workers"] = np.log(p["index"]) * 100, p["field"].map(fields["workers"])
    wide = p.pivot(index="field", columns="q", values="y")
    boom = wide[[quarter(2021, 4), quarter(2022, 1)]].mean(axis=1) - wide[quarter(2019, 4)]
    p["boom"] = p["field"].map((boom - boom.mean()) / boom.std())
    return p, fields


def effect(p, scores=("exposure",), after=quarter(2022, 4) + 1, weight=None):
    X = pd.DataFrame({s: p[s] * (p["q"] >= after) for s in scores})
    w = np.ones(len(p)) if weight is None else p[weight]
    r = summary(*fit(p["y"].to_numpy(), X, w, [p["field"], p["q"]], p["field"]), scores[0])
    return {k: r[k] for k in ("effect", "low", "high", "p")} | {"fields": p["field"].nunique()}


def by_quarter(p, base=quarter(2019, 4)):
    times = [t for t in sorted(p["q"].unique()) if t != base]
    X = pd.DataFrame({str(t): p["exposure"] * (p["q"] == t) for t in times})
    out = fit(p["y"].to_numpy(), X, np.ones(len(p)), [p["field"], p["q"]], p["field"])
    return pd.DataFrame({t: summary(*out, str(t)) for t in times}).T


def checks(p):
    base, heavy = quarter(2019, 4), p["degree"] > p.groupby("field")["degree"].first().median()
    before = p[p["q"] <= quarter(2022, 3)]
    return pd.DataFrame({
        "main": effect(p), "same share of graduates": effect(p, ("exposure", "degree")),
        "without tech": effect(p[~p["field"].isin(TECH)]), "weighted by size": effect(p, weight="workers"),
        "same size of 2021 boom": effect(p, ("exposure", "boom")),
        "without the 3 highest scores": effect(p[~p["field"].isin(
            p.groupby("field")["exposure"].first().nlargest(3).index)]),
        "Feb 2020 against 2024 on": effect(p[(p["q"] == base) | (p["q"] >= quarter(2024, 1))]),
        "fields with more graduates": effect(p[heavy]), "fields with fewer graduates": effect(p[~heavy]),
        "share of graduates alone": effect(p, ("degree",)),
        "GPT score, 2023": effect(p, ("gpt_2023",)), "AIOE score, 2021": effect(p, ("aioe_2021",)),
        "AIOE score, same share of graduates": effect(p, ("aioe_2021", "degree")),
        "placebo, mid 2021": effect(before, after=quarter(2021, 3))}).T


def growth_since(p, start=quarter(2023, 4)):
    """Yearly growth of the gap after `start`."""
    p = p[p["q"] >= start]
    X = pd.DataFrame({"per year": p["exposure"] * (p["q"] - start) / 4})
    r = summary(*fit(p["y"].to_numpy(), X, np.ones(len(p)), [p["field"], p["q"]], p["field"]), "per year")
    return {k: round(r[k], 1) for k in ("effect", "low", "high")}


def shuffle(p, draws=5000, seed=1):
    wide = p.pivot(index="field", columns="q", values="y")
    late = wide.columns >= quarter(2023, 1)
    c = (wide.loc[:, late].mean(axis=1) - wide.loc[:, ~late].mean(axis=1)).to_numpy()
    x = p.groupby("field")["exposure"].first().loc[wide.index].to_numpy()
    slope = lambda v: ((v - v.mean()) * c).sum() / ((v - v.mean()) ** 2).sum()
    rng = np.random.default_rng(seed)
    return np.mean([abs(slope(rng.permutation(x))) >= abs(slope(x)) for _ in range(draws)])


def save(fig, name, title, subtitle):
    h = fig.get_figheight()
    fig.text(.025, 1 - .28 / h, title, fontsize=18, weight="bold", va="top")
    fig.text(.025, 1 - .72 / h, subtitle, fontsize=11.5, color=GREY, va="top", linespacing=1.4)
    fig.text(.025, .14 / h, SOURCE, fontsize=8.5, color=GREY)
    fig.savefig(HERE / "charts" / name, dpi=160)
    plt.close(fig)


def chart_fields(p, fields, shown=10):
    last = p[p["q"] == p["q"].max()].set_index("field")["index"] - 100
    t = last.sort_values()
    t = pd.concat([t.head(shown), t.tail(shown)])
    high = fields["exposure"].loc[t.index] >= 20
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_axes([.31, .06, .63, .755])
    y = np.arange(len(t)) + (np.arange(len(t)) >= shown) * .9
    ax.barh(y, t, height=.62, color=np.where(high, BLUE, "#c9c9c9"))
    for yy, v in zip(y, t):
        ax.annotate(f"{v:+.0f}%", (v, yy), xytext=(5 if v > 0 else -5, 0), textcoords="offset points",
                    ha="left" if v > 0 else "right", va="center")
    ax.axvline(0, color=LINE, lw=1)
    ax.set_yticks(y, [i.replace("&", "and") for i in t.index], color=INK, fontsize=11.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(min(t.min() * 1.25, -48), t.max() * 1.12)
    ax.margins(y=.02)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, "#c9c9c9")],
              ["Uses AI a lot", "Uses it a little or not at all"], ncol=2, frameon=False, loc="lower left",
              bbox_to_anchor=(-.01, 1), handlelength=1, handleheight=1)
    save(fig, "1_job_ads.png", "Job ads by field, compared with before covid",
         f"Change from February 2020 to late 2026. The {shown} fields with the lowest and highest levels")


def chart_time(p, fields):
    group = pd.qcut(fields["exposure"], 3, labels=["low", "middle", "high"])
    t = p.assign(g=p["field"].map(group).astype(str)).groupby(["q", "g"])["index"].mean().unstack()
    gap = by_quarter(p).astype(float)
    # quarters are drawn at their midpoint; February 2020 and the rest of that quarter come first
    x = lambda q: np.where(np.asarray(q) == quarter(2019, 4), 2020.1, np.where(
        np.asarray(q) == quarter(2020, 1), 2020.2, np.asarray(q) / 4 + .125))
    fig = plt.figure(figsize=(13, 5.9))
    a, b = fig.add_axes([.05, .125, .36, .56]), fig.add_axes([.58, .125, .39, .56])
    for g, colour, label in (("low", SOFT, "Fields that use\nAI least"), ("high", BLUE, "Fields that use\nAI most")):
        a.plot(x(t.index), t[g], color=colour, lw=3)
        a.annotate(label, (x(t.index)[-1], t[g].iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    b.fill_between(x(gap.index), gap["low"], gap["high"], color=BLUE, alpha=.15, lw=0)
    b.plot(x(gap.index), gap["effect"], color=BLUE, lw=3)
    b.axhline(0, color=LINE, lw=1)
    notes = (("Job ads", "February 2020 = 100. Lowest and highest third of fields"),
             ("Difference linked to AI score", "Log points per standard deviation of AI score, with 95% interval"))
    for ax, (title, note) in zip((a, b), notes):
        ax.axvline(2022.92, color=GREY, lw=1.2, ls=(0, (5, 3)), zorder=1)
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=26)
        ax.text(0, 1.04, note, transform=ax.transAxes, color=GREY, fontsize=10)
        ax.set_xticks(range(2020, 2027))
        ax.grid(axis="y", color="#eeeeee")
    a.text(2023, a.get_ylim()[0] + 4, "ChatGPT", color=GREY, fontsize=10)
    save(fig, "5_job_ads_ai.png", "Job ads and AI", f"{p['field'].nunique()} fields, quarterly, 2020 to 2026")


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(Path(sys.argv[2]))
    p, fields = load()
    chart_fields(p, fields)
    chart_time(p, fields)
    print("Log points per standard deviation of AI score\n", checks(p).astype(float).round(3).to_string())
    print("shuffled scores, p =", shuffle(p))
    print("growth of the gap per year since late 2023", growth_since(p))
    gap = by_quarter(p).astype(float)
    gap.index = [f"{t // 4} Q{t % 4 + 1}" for t in gap.index]
    print(gap[["effect", "low", "high"]].round(1).T.to_string())
    everything = p.groupby("q").apply(lambda d: np.average(d["index"], weights=d["workers"]), include_groups=False)
    print("size-weighted average index, 2022 Q1 and latest", everything[quarter(2022, 1)].round(0), everything.iloc[-1].round(0))
