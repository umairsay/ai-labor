"""One row per Census occupation code: its AI exposure, field, pay and education."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def load(folder=HERE / "data"):
    book = folder / "occupation_codes.xlsx"
    codes = pd.read_excel(book, sheet_name="2018 Census Occ Code List", header=None, dtype=str)
    codes = codes.apply(lambda c: c.str.strip())
    is_job = codes.apply(lambda r: r.str.fullmatch(r"\d{4}").any() and
                         r.str.fullmatch(r"\d\d-[\dX]{4}").any(), axis=1)
    rows = []
    for _, r in codes[is_job].iterrows():
        v = r.dropna().tolist()
        occ = next(x for x in v if x.isdigit() and len(x) == 4)
        soc = next(x for x in v if x[2:3] == "-")
        rows.append((int(occ), soc, max(v, key=lambda x: (not x[:2].isdigit(), len(x)))))
    out = pd.DataFrame(rows, columns=["occ", "soc", "title"]).drop_duplicates("occ")

    jobs = pd.read_excel(folder / "occupation.xlsx", sheet_name="Table 1.2", skiprows=1)
    jobs = jobs[jobs["Occupation type"] == "Line item"]
    jobs = pd.DataFrame({
        "soc6": jobs["2024 National Employment Matrix code"],
        "workers": pd.to_numeric(jobs["Employment, 2024"]),
        "pay": pd.to_numeric(jobs["Median annual wage, dollars, 2024[1]"].astype(str)
                             .str.replace(r"[^0-9.]", "", regex=True)),
        "degree": jobs["Typical education needed for entry"].astype(str)
                      .str.contains("Bachelor|Master|Doctoral").astype(float)})
    score = pd.read_csv(folder / "job_exposure.csv")[["occ_code", "observed_exposure"]]
    jobs = jobs.merge(score, left_on="soc6", right_on="occ_code", how="left")

    def lookup(soc):
        """Match a Census SOC code to BLS codes. Combined codes get an employment-weighted average."""
        stem = soc.rstrip("X")
        for s in (stem, stem.rstrip("0"), soc[:6] + "0"):  # last: BLS combines what Census splits
            hit = jobs[jobs["soc6"].str.startswith(s)]
            hit = hit.dropna(subset=["observed_exposure"])
            if len(hit):
                w = hit["workers"]
                pay = hit.dropna(subset=["pay"])
                return pd.Series({"exposure": np.average(hit["observed_exposure"], weights=w) * 100,
                                  "pay": np.average(pay["pay"], weights=pay["workers"]) if len(pay) else np.nan,
                                  "degree": np.average(hit["degree"], weights=w), "matched": len(hit)})
        return pd.Series({"exposure": np.nan, "pay": np.nan, "degree": np.nan, "matched": 0})

    out = out.join(out["soc"].apply(lookup))
    out["field"] = out["soc"].str[:2]

    # codes not affected by the 2020 revision
    x = pd.read_excel(book, sheet_name="2010 to 2018 Crosswalk ", header=None, dtype=str, skiprows=4)
    x = x.apply(lambda c: c.str.strip()).iloc[:, :6].ffill()
    x.columns = ["soc10", "occ10", "title10", "soc18", "occ18", "title18"]
    x = x[x["occ10"].str.fullmatch(r"\d{4}") & x["occ18"].str.fullmatch(r"\d{4}")].drop_duplicates(["occ10", "occ18"])
    one = (x.groupby("occ10")["occ18"].transform("nunique") == 1) & (x.groupby("occ18")["occ10"].transform("nunique") == 1)
    out["stable"] = out["occ"].isin(x[one & (x["occ10"] == x["occ18"])]["occ18"].astype(int))
    return out


if __name__ == "__main__":
    o = load()
    print(len(o), "codes,", o["exposure"].notna().sum(), "with a score,", o["stable"].sum(), "unchanged in 2020")
    print(o[o["exposure"].isna()][["occ", "soc", "title"]].to_string())
    print(o.sort_values("exposure", ascending=False).head(12).round(1).to_string())
