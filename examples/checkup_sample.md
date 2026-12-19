# Synthetic demo

Not a trading result. Seed 0 generates 365 daily returns for each of 40 pure-noise variants; all 40 trials are counted.

Regenerate this full report and its PNG excerpt offline with `python3 examples/checkup_preview.py` (PNG needs the optional examples extra).

# Overfitting checkup

> **Read this first.** This checkup can only lower the risk of shipping an overfitted backtest. It cannot show that a strategy will make money: a result can pass every line and still lose money live.

## Summary

Overall: **FAIL** (the worst verdict below).

- Results read: 40 (result_1, result_2, result_3, result_4, result_5, result_6, result_7, result_8, result_9, result_10, result_11, result_12, result_13, result_14, result_15, result_16, result_17, result_18, result_19, result_20, and 20 more)
- Described: result_20
- Observations: 365 returns (no dates given)
- Trials counted (N): 40
- Coverage: not recorded (matrix built without align_returns)
- Serial dependence: none material (autocorrelation time 1.0 \< 1.5); every row counted as one observation
- Bootstrap: circular blocks of 5, 2000 resamples, seed 0

## Results

| Check | Value | Verdict | What it means |
|---|---|---|---|
| Annualised Sharpe | 1.66 | PASS | Return per unit of risk is solid before costs. |
| Max drawdown | 10.2% | INFO | The equity curve fell 10.2% from its peak at worst. This shows how much loss you must be able to bear, not overfitting, so it has no verdict. |
| Drawdown risk (bootstrap) | 13.2% / 23.5% | INFO | Reshuffling the returns in blocks, the max drawdown was 13.2% in a typical reshuffle and up to 23.5% in the worst 5%. The order of returns is luck too: be ready for the larger number. This is about loss you must bear, not overfitting, so it has no verdict. |
| PSR (probabilistic Sharpe) | 0.950 | PASS | Likely better than zero skill (95% confident), allowing for the sample length and shape. |
| DSR (deflated Sharpe, N=40) | 0.297 | FAIL | Not convincing after allowing for 40 tries; the best of many tries often looks good by chance. |
| Minimum track record (MinTRL) | not reachable | FAIL | The Sharpe ratio is not above the best of 40 tries by luck, so no length of record would be enough. |
| Sharpe 95% interval (bootstrap) | 1.66 [-0.32, 3.65] | CAUTION | The range includes zero, so the edge is not clearly separate from chance. |
| PBO (backtest overfitting) | 0.79 | FAIL | The best-looking version usually did worse than average on unseen data (0.5 is pure noise). The chosen version lost money on unseen data in 76% of splits; its unseen Sharpe averaged -0.32 times its in-sample Sharpe. |
| SPA (data snooping) | 0.850 | FAIL | No evidence that the best of the 40 results beats not trading once picking it is allowed for (p = 0.850); its edge may come from the search. It sees only these results, not versions you did not save; DSR counts those. |
| Effective trials | 34.7 | INFO | Of 40 results, about 34.7 behave as independent trials (a lower number means near copies of each other). N used for DSR is 40. |

## Notes

- Sharpe, PSR, DSR and the bootstrap describe the result with the highest Sharpe (result_20), the one you would be tempted to use.
- PSR and the bootstrap interval are not corrected for choosing the best of several results; DSR and PBO are. Read those two first.

## Thresholds used

The thresholds are conventions from the literature and practice, not guarantees. Do not loosen them to make a result look better; a stricter bar is safer.

| Check | Pass | Caution | Fail |
|---|---|---|---|
| Annualised Sharpe | 1.00 or more | 0.50 to below 1.00 | below 0.50 |
| PSR | 0.95 or more | 0.90 to below 0.95 | below 0.90 |
| DSR | 0.95 or more | 0.90 to below 0.95 | below 0.90 |
| PBO | 0.20 or less | above 0.20 to 0.50 | above 0.50 |
| Sharpe 95% interval | lower end above 0 | range includes 0, estimate above 0 | upper end at or below 0, or estimate at or below 0 |
| MinTRL (record available / needed) | 1.00 or more | 0.607 to below 1.00 | below 0.607, or not reachable |
| SPA p-value | 0.05 or less | above 0.05 to 0.10 | above 0.10 |
| Max drawdown, drawdown risk, effective trials | no verdict |  |  |

With fewer than 180 observations no line can pass (at most caution); with fewer than 30 the checkup refuses to run.
