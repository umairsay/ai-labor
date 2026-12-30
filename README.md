# ai-labor

Has AI changed jobs, pay or unemployment in the US? I compare jobs that use AI a lot with jobs that don't, before and after ChatGPT came out, using 12 years of monthly survey data.

**Short answer:** not in a way that holds up so far. Pay has grown at the same rate in both. Unemployment looks like it rose more in jobs that use AI, but covid explains most of that. The number of jobs is less certain, and a small drop is still possible.

![Jobs, pay and unemployment, before and after ChatGPT](charts/1_outcomes.png)

Pay and unemployment have followed similar paths in both groups since 2022. Employment has not: it is down about 2% in occupations that use AI a lot and up about 2% in the rest. The rest of this page asks whether that gap is AI or ordinary variation between occupations.

This figure covers occupations whose survey code did not change in 2020, about 62% of workers. Across all occupations with an AI score, employment since 2022 is flat in those that use AI a lot and up about 3% in the rest.

## Empirical strategy

The design is a difference-in-differences with a continuous treatment. For occupation $o$ in quarter $t$, the main specification is

$$y_{ot} = \beta \, (AI_o \times Post_t) + \alpha_o + \gamma_t + \varepsilon_{ot}$$

where $AI_o$ is the occupation's AI exposure score and $Post_t$ equals one from the first quarter of 2023. Occupation effects $\alpha_o$ absorb fixed differences between occupations, and quarter effects $\gamma_t$ absorb shocks common to all of them. $\beta$ is the change in an outcome after ChatGPT for a more exposed occupation relative to a less exposed one. Results are reported for a 30 point difference in exposure. Regressions are weighted by occupation size, and standard errors are clustered by occupation.

In plain terms: did the gap between high and low AI jobs change after ChatGPT?

This has a causal interpretation only under parallel trends, meaning the two groups would have moved together without AI. Because exposure is continuous, it also assumes that jobs with different levels of exposure would have responded to AI in the same way. The first can be partly checked with the years before ChatGPT. The second cannot be tested here.

## Event study

![Difference between high and low AI jobs, by year](charts/2_by_year.png)

None of the three outcomes shows a clear break after ChatGPT. For employment and unemployment, the largest movements come in 2020, during covid.

A joint test does not reject equal trends before 2022 for pay (p = 0.92) or employment (p = 0.15). For unemployment it is borderline (p = 0.07), which is one more reason to be careful with that result.

## Results

![Estimated effect under different specifications](charts/3_checks.png)

- **Pay:** the main estimate is +0.5%, with a 95% confidence interval from -0.3% to +1.3%.
- **Employment:** the main estimate is -1.1%, with an interval from -3.8% to +1.5%.
- **Unemployment:** the main estimate is an increase of 0.4 percentage points, with an interval from 0.1 to 0.8. It is statistically significant, including after a Holm correction for three outcomes (p = 0.03) and in a permutation test (p = 0.02). I still do not interpret it as an effect of AI. A placebo date in 2018 also gives a significant increase, of 0.3 points, and the estimate is smaller and no longer significant when 2020 and 2021 are excluded. Less exposed occupations were hit harder by covid and recovered more, which shows up as a relative increase for the others.

Among desk jobs only, more exposed occupations have about 3% fewer workers and 1.3% higher pay. This pattern is consistent with AI replacing some work, but it appears in one specification out of nine and is weaker within fields.

## Interpretation

So far, the data show no clear effect of AI on employment, pay or unemployment at the level of occupations. This does not rule out small effects, changes in how people do the same job, or effects on specific groups of workers.

Employment is the outcome to watch as more months are released, especially within desk jobs.

## Methods

- Difference-in-differences with a continuous treatment, occupation and quarter fixed effects
- Event study with a test for differences in trends before treatment
- Synthetic difference-in-differences ([Arkhangelsky et al., 2021](https://www.aeaweb.org/doi/10.1257/aer.20190159)), implemented in [`synthetic.py`](code/synthetic.py)
- Placebo treatment date, permutation test, and Holm correction for testing three outcomes

The [design](DESIGN.md) was set before estimation, and lists what was added later. The estimates behind the figures are in [`results.csv`](results.csv).

## Limitations

- AI exposure is measured from recent use, not before treatment, so it could partly reflect changes that came after ChatGPT.
- Workers can move between occupations. If AI pushes people from exposed jobs into other jobs, the comparison group is affected too.
- Exposure is measured by occupation, but people in the same occupation can use AI very differently.
- About 14% of workers are in occupations with no exposure score, including home health aides, and are excluded.
- Employment by occupation is measured with noise, so those intervals are wide.
- The survey hides the highest earnings, so pay is capped at the 90th percentile each year. Changes at the very top are not covered.
- The synthetic estimate compares occupations above and below a score of 20. The two groups are about 33 points apart on average, close to the 30 used elsewhere.

## Run it

```
pip install -r requirements.txt
python code/analysis.py
```

This reproduces every figure and estimate from `data/panel.csv`. To rebuild the panel from the raw survey files, run `python code/download.py` and then `python code/panel.py`.

## Data

- [Current Population Survey](https://www.census.gov/programs-surveys/cps.html), 142 monthly files, 6.7 million survey responses from workers and job seekers aged 22 to 64. October 2025 was never collected because of the government shutdown.
- [Anthropic Economic Index](https://www.anthropic.com/economic-index): how much of each occupation's work AI is already being used for
- [BLS Employment Projections](https://www.bls.gov/emp/): typical pay and education for each occupation
