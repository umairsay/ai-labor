# ai-labor

Did AI change jobs, pay or unemployment in the US? A before and after study of ChatGPT, using 12 years of monthly survey data.

![Jobs, pay and unemployment, before and after ChatGPT](charts/1_outcomes.png)

Since 2022, pay and unemployment have moved about the same in jobs that use AI a lot and jobs that don't. The number of jobs has not: it is down about 2% in the ones that use it a lot, and up about 2% in the rest.

The chart only covers occupations whose survey code did not change in 2020, about 62% of workers. With every occupation included, jobs that use AI a lot are flat since 2022 and the rest are up about 3%.

To check whether that is AI, I compare occupations that use AI more with ones that use it less, before and after ChatGPT.

## Year by year

![Difference between high and low AI jobs, by year](charts/2_by_year.png)

I see no clear break after ChatGPT in any of the three. The largest swing is covid.

## How sure am I

![Estimated effect under different specifications](charts/3_checks.png)

- **Pay:** no clear effect. The main estimate is +0.5%, with a range from -0.3% to +1.3%.
- **Jobs:** no clear effect, but less certain. The main estimate is -1.1%, with a range from -3.8% to +1.5%.
- **Unemployment:** the main estimate says it rose 0.4 points more in jobs that use AI more. I don't read that as AI. A placebo date in 2018 also finds an increase, and the estimate is smaller and not significant without 2020 and 2021. Jobs that use AI less were hit harder in covid and recovered more.

Among desk jobs only, the ones that use AI more have about 3% fewer workers and 1.3% higher pay. This is one specification out of nine, and it is weaker within fields, so it could be chance.

## What it means

I don't find a clear effect of AI on jobs, pay or unemployment so far. Small effects, changes in how people do the same job, and effects on specific groups could still be there.

## Where to next

As more months come out, I would watch the number of jobs in work that uses AI a lot, and the desk job comparison.

## How it works

- Difference-in-differences with a continuous treatment, occupation and quarter fixed effects, and standard errors clustered by occupation
- Event study with a test for movement before ChatGPT
- Synthetic difference-in-differences, written in [`synthetic.py`](code/synthetic.py)
- Placebo date, permutation test, and Holm-adjusted p-values

I wrote the [design](DESIGN.md) first and listed what I added later. The estimates behind the charts are in [`results.csv`](results.csv).

Limits:

- The AI scores come from recent use, not from before ChatGPT.
- People in the same occupation can use AI very differently.
- About 14% of workers are in jobs with no AI score, including home health aides, so they are left out.
- Job counts by occupation are noisy, so the intervals for jobs are wide.
- The survey hides the highest pay, so pay is capped at the 90th percentile each year. Changes at the very top are not covered.
- The synthetic estimate compares jobs above and below an AI score of 20. The two groups are about 33 points apart on average, close to the 30 used everywhere else.

## Run it

```
pip install -r requirements.txt
python code/analysis.py
```

That makes every chart and number from `data/panel.csv`. To rebuild the panel from the raw survey files, run `python code/download.py` and then `python code/panel.py`.

## Data

- [Current Population Survey](https://www.census.gov/programs-surveys/cps.html), 142 monthly files, 6.7 million survey responses from workers and job seekers aged 22 to 64. October 2025 was never collected because of the government shutdown.
- [Anthropic Economic Index](https://www.anthropic.com/economic-index): how much of each occupation's work AI is already being used for
- [BLS Employment Projections](https://www.bls.gov/emp/): typical pay and education for each occupation
