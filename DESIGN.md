# Design

**Question:** after ChatGPT came out (30 Nov 2022), did jobs, pay or unemployment move differently in occupations that use AI more?

Set before estimating the results in the README:

- **Data:** monthly Current Population Survey, January 2015 to November 2026, ages 22 to 64.
- **Treatment:** how much of an occupation's work AI is being used for (Anthropic Economic Index), as a continuous score.
- **Outcomes:** log number of workers, average log weekly pay, and the unemployment rate by current or last occupation. All three are reported.
- **Main model:** outcome on AI score x after, with occupation and quarter fixed effects, weighted, errors clustered by occupation. It starts in 2021 to avoid the 2020 change in occupation codes.
- **Checks:** 2015 start with unchanged codes, no covid years, no computer jobs, same pay and education, desk jobs only, same field, a placebo date, a permutation test, and a pre-trend test.

This was the second question asked of the same data. The first was about workers aged 22 to 25. Their share grew more slowly in jobs that use AI more, but there was no clear effect within fields. The desk job check came out of that first look.

Added after seeing results:

- Synthetic difference-in-differences.
- Holm adjustment for the three outcomes.
- The pay cap. It was first fixed at the survey's old limit of $2,884.61, which hid more pay in high-paid jobs every year. It is now the 90th percentile of each year. This moved the main pay estimate from +0.1% to +0.5%.
- The year-by-year chart is centered on the 2015 to 2022 average, not a single quarter.
- Job finding and job loss, by education and by reason for unemployment. This part is descriptive.

- Two other AI scores, one published before ChatGPT.
- The size of change the main test can detect, and results by level of AI score.
- Job ads by field. The two tests, whether ads fell more in fields that use AI more or employ more graduates, were set before estimating them.

Tested and left out of the README because the result did not hold up:

- Whether AI exposure changed job finding, job loss, switching occupation, or the same person's pay a year later. Job loss and switching also show up at the 2018 placebo date, and the pay result disappears without people whose pay changed by about half or more.
- Whether states with more growth in graduates saw a larger drop in the degree advantage. The estimate is too imprecise to say.
- Whether graduates are out of work for longer than six months more often. The change since 2022 is not significant.
- Whether the pay gap between graduates and others narrowed. The adjusted trend is not significant.
