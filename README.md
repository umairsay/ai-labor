# ai-labor

Where were we, where are we, and where to next? This is an orientation deep dive into where things are at and headed in work, across workers, and AI's role in it all. There is no thesis. I'm just trying to see.

![Job ads by field, compared with before covid](charts/1_job_ads.png)

Employers are advertising far more jobs in healthcare, engineering and construction than before covid, and fewer in software, data, marketing and media. Most of the fields with the largest drops are ones where AI is used a lot.

**Is it AI?** I compare work that uses AI a lot with work that doesn't, before and after ChatGPT, using 12 years of monthly survey data and almost seven years of job ads.

**Short answer**

- **Jobs, pay and unemployment:** no clear effect of AI so far. The test would pick up large changes, not small ones.
- **Job ads:** they fell more in fields that use AI more. But the drop started before ChatGPT and stopped growing in 2023, while use of AI kept spreading, so AI does not look like the main cause.
- **Finding a job:** it is harder than in 2022, and a degree no longer helps people find one sooner.

## Jobs, pay and unemployment

![Jobs, pay and unemployment, before and after ChatGPT](charts/2_outcomes.png)

Pay and unemployment have followed similar paths in both groups since 2022. Employment has not: it is down about 2% in occupations that use AI a lot and up about 2% in the rest.

This figure covers occupations whose survey code did not change in 2020, about 62% of workers. Across all occupations with an AI score, employment since 2022 is flat in those that use AI a lot and up about 3% in the rest.

### Empirical strategy

The design is a difference-in-differences with a continuous treatment. For occupation $o$ in quarter $t$, the main specification is

$$y_{ot} = \beta \, (AI_o \times Post_t) + \alpha_o + \gamma_t + \varepsilon_{ot}$$

where $AI_o$ is the occupation's AI exposure score and $Post_t$ equals one from the first quarter of 2023. Occupation effects $\alpha_o$ absorb fixed differences between occupations, and quarter effects $\gamma_t$ absorb shocks common to all of them. $\beta$ is the change in an outcome after ChatGPT for a more exposed occupation relative to a less exposed one. Results are reported for a 30 point difference in exposure. Regressions are weighted by occupation size, and standard errors are clustered by occupation.

In plain terms: did the gap between high and low AI jobs change after ChatGPT?

This has a causal interpretation only under parallel trends, meaning the two groups would have moved together without AI. Because exposure is continuous, it also assumes that jobs with different levels of exposure would have responded to AI in the same way. The first can be partly checked with the years before ChatGPT. The second cannot be tested here.

### Event study

![Difference between high and low AI jobs, by year](charts/3_by_year.png)

None of the three outcomes shows a clear break after ChatGPT. For employment and unemployment, the largest movements come in 2020, during covid.

A joint test does not reject equal trends before 2022 for pay (p = 0.92) or employment (p = 0.15). For unemployment it is borderline (p = 0.07), which is one more reason to be careful with that result.

### Results

![Estimated effect under different specifications](charts/4_checks.png)

- **Pay:** the main estimate is +0.5%, with a 95% confidence interval from -0.3% to +1.3%.
- **Employment:** the main estimate is -1.1%, with an interval from -3.8% to +1.5%. This test can reliably detect a change of about 4% or more, so a smaller drop could be missed. For pay the figure is about 1%.
- **Unemployment:** the main estimate is an increase of 0.4 percentage points, with an interval from 0.1 to 0.8. It is statistically significant, including after a Holm correction for three outcomes (p = 0.03) and in a permutation test (p = 0.02). I still do not interpret it as an effect of AI. A placebo date in 2018 also gives a significant increase, of 0.3 points, and the estimate is smaller and no longer significant when 2020 and 2021 are excluded. The increase is also largest in occupations with a middle AI score, not in the most exposed ones.

Among desk jobs only, more exposed occupations have about 3% fewer workers and 1.3% higher pay. This appears in one specification out of nine and is weaker within fields.

**Does the AI score matter?** The main score measures recent use, so it could partly reflect what happened after ChatGPT. I repeated the tests with a score published in 2021, before ChatGPT, and one from 2023 based on tasks and not on use. Neither shows a fall in employment in more exposed occupations. With the 2021 score, employment rose slightly. The unemployment estimate again appears at the placebo date.

## Job ads

![Job ads and AI](charts/5_job_ads_ai.png)

The survey covers people who have jobs or want them. Job ads show what employers are looking for. The same design applied to 45 fields on Indeed gives a clear difference: after ChatGPT, ads fell about 12% more in a field with an AI score one standard deviation higher (95% interval 7% to 17%).

This holds without tech, without the three fields with the highest scores, when fields are weighted by size, when comparing fields with a similar share of graduates, and when comparing 2024 onwards with February 2020. Shuffling the scores 5,000 times never gives a difference this large. It is weaker with the other two AI scores, and with the 2021 score it is only clear when comparing fields with a similar share of graduates.

**Is that AI?** The timing suggests it is not the main cause. The gap began to open in the spring of 2022, before ChatGPT. Close to half of it was there by the end of that year. It stopped growing in late 2023 and has been flat since, while use of AI has kept growing. The early start also means the gap cannot be read as the effect of ChatGPT, because the two groups were already moving apart when it came out.

**Is it the end of the 2021 hiring boom?** No. Holding the size of that boom fixed gives almost the same result. Interest rates began to rise in March 2022, close to when the gap opened, but I have not tested that explanation.

## Finding a job

The survey interviews the same people in consecutive months, which makes it possible to see who finds a job and who loses one.

**Is it harder to find a job, or easier to lose one?** Harder to find one. In 2022, 29.5% of unemployed people had a job a month later. In 2026 it is 24.4%, a drop of 5.3 points (95% interval 3.0 to 7.6). The monthly rate of moving from work to unemployment has not increased. Job finding fell for people from jobs that use AI a lot and for the rest.

**What else changed?** The number of unemployed people aged 22 to 64 rose from 4.6 to 5.5 million, while job ads fell by about a third from early 2022. More people are looking and there are fewer openings, but these data do not show why openings fell.

**Does it differ by education?** Yes. People with a degree used to find a job faster than people without one. They no longer do.

![Finding and losing a job, with and without a degree](charts/6_degrees.png)

In 2015, 27.2% of unemployed graduates found a job each month, compared with 22.7% of people without a degree. In 2026 the figures are 23.1% and 25.0%. The difference has narrowed by about 0.5 points a year (95% interval 0.3 to 0.6). The trend is similar when overall unemployment is held fixed, so it is not only the business cycle. It is the same size using only the years up to 2022, so it began before ChatGPT. An added effect since then is possible: the estimate is -0.3 points, with an interval from -2.5 to +1.9.

The share of graduates in the labor force who are unemployed after losing a job has nearly doubled since 2022, from 0.56% to 1.07%. For people without a degree it went from 1.08% to 1.21%.

**Are employers looking for fewer graduates?** Not in general. Ads did not fall more in fields that employ more graduates. Among those fields, ads fell much more where AI is used a lot, such as software, data and marketing, than where it is not, such as medicine and engineering. This suggests that the kind of work a graduate does matters. The survey does not record what people studied.

## Conclusion

Demand for workers, measured by job ads, is well above its level before covid in healthcare, engineering and construction, and below it in software, data, marketing and media. That split lines up with where AI is used, but it started before ChatGPT, and these data do not show what caused it. So far there is no clear effect of AI on employment, pay or unemployment.

This does not rule out small effects, changes in how people do the same job, or effects on specific groups of workers.

## Methods

- Difference-in-differences with a continuous treatment, two-way fixed effects and clustered standard errors
- Event studies, tests for differences in trends before treatment, and placebo dates
- Synthetic difference-in-differences ([Arkhangelsky et al., 2021](https://www.aeaweb.org/doi/10.1257/aer.20190159)), implemented in [`synthetic.py`](code/synthetic.py)
- Permutation tests, and a Holm correction for testing three outcomes
- Monthly job finding and job loss rates from matched survey responses. Changes compare the same calendar months, and the degree trend uses Newey-West standard errors

The [design](DESIGN.md) of the main test was set before estimation. It lists what was added later and what was tested and left out. The estimates behind the main test are in [`results.csv`](results.csv).

## Limitations

- Workers can move between occupations. If AI pushes people from exposed jobs into other jobs, the comparison group is affected too.
- Exposure is measured by occupation, but people in the same occupation can use AI very differently.
- About 14% of workers are in occupations with no exposure score, including home health aides, and are excluded from the main test.
- Employment by occupation is measured with noise, so those intervals are wide.
- The survey hides the highest earnings, so pay is capped at the 90th percentile each year.
- The synthetic estimate compares occupations above and below a score of 20. The two groups are about 33 points apart on average, close to the 30 used elsewhere.
- Job ads start in February 2020, so there is no normal period before covid to compare with. They cover one website, and I matched its fields to occupations by hand.
- About a third of unemployed people cannot be matched to the next month. Match rates are similar for people with and without a degree.
- The sections on job ads and finding a job were added after the main results. Several breakdowns were tried, and only patterns that held up across checks are reported.

## Run it

```
pip install -r requirements.txt
python code/analysis.py
python code/postings.py
python code/flows.py
```

This reproduces every figure and estimate from the files in `data`. To rebuild them, run `python code/download.py`, `python code/panel.py` and `python code/flows.py build`. Then clone the three repositories linked below into one folder and run `python code/postings.py build FOLDER`.

## Data

- [Current Population Survey](https://www.census.gov/programs-surveys/cps.html), US Census Bureau and BLS. 142 monthly files, 6.7 million survey responses from workers and job seekers aged 22 to 64. October 2025 was never collected because of the government shutdown.
- [Job postings index](https://github.com/hiring-lab/job_postings_tracker), Indeed Hiring Lab, CC BY 4.0. Averaged here to months.
- [Anthropic Economic Index](https://www.anthropic.com/economic-index): how much of each occupation's work AI is already being used for.
- [AI Occupational Exposure](https://github.com/AIOE-Data/AIOE), Felten, Raj and Seamans (2021), Strategic Management Journal 42(12).
- [GPTs are GPTs](https://github.com/openai/GPTs-are-GPTs), Eloundou, Manning, Mishkin and Rock (2023).
- [BLS Employment Projections](https://www.bls.gov/emp/): typical pay and education for each occupation.
