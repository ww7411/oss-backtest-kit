# Methods

What each line of the overfitting checkup computes, where the formula comes
from, and how it is graded. Code: `src/oss_backtest_kit/stats.py` (formulas)
and `src/oss_backtest_kit/checkup.py` (verdicts). Requirements and their tests:
`docs/SPEC_B.md`.

Notation: `r` is the described result's per-period returns (fractions, one row
per period), `T` its number of rows, `SR` the per-period Sharpe ratio
`mean(r) / std(r)` (sample standard deviation), `skew` the skewness and `kurt`
the raw (non-excess) kurtosis of `r`, `N` the number of trials (`--trials`).
`Phi` is the standard normal distribution function and `z_p` its p-quantile.

The thresholds are conventions from the literature and practice, not
guarantees. A result can pass every line and still lose money live.

## Which rows count

When the returns are serially dependent (autocorrelation time `tau >= 1.5`,
`stats.autocorr_time`), PSR, DSR, MinTRL and the sample-size rules use the
effective count `T / tau` instead of `T`, and the bootstrap block is at least
`ceil(tau)`. With fewer than 180 (effective) observations, too few non-zero
returns, or more than 5% of the rows excluded by date alignment, no line can
pass. Without `--trials`, DSR, MinTRL and SPA cannot pass.

## Lines with a verdict

| Line | Formula | Pass | Caution | Fail |
|---|---|---|---|---|
| Annualised Sharpe | `SR * sqrt(periods per year)` | >= 1.0 | >= 0.5 | below 0.5 |
| PSR | `Phi((SR - 0) * sqrt(T - 1) / sqrt(1 - skew * SR + (kurt - 1) / 4 * SR^2))` (Bailey and Lopez de Prado 2012) | >= 0.95 | >= 0.90 | below 0.90 |
| DSR | PSR against `SR*`, the expected best Sharpe of `N` tries by luck (Bailey and Lopez de Prado 2014); the variance across trials is the larger of the saved results' Sharpe variance and the null sampling variance | >= 0.95 | >= 0.90 | below 0.90 |
| MinTRL | see below | ratio >= 1.0 | >= 0.607 | below 0.607 or not reachable |
| Sharpe 95% interval | circular block bootstrap of the annualised Sharpe, percentile interval | lower end above 0 | range includes 0, estimate above 0 | upper end or estimate at or below 0 |
| PBO | CSCV, 8 blocks, 70 splits (Bailey, Borwein, Lopez de Prado and Zhu 2017) | <= 0.20 | <= 0.50 | above 0.50 |
| SPA | see below | p <= 0.05 | p <= 0.10 | p above 0.10 |

The overall verdict is the worst verdict of all lines. Lines marked INFO have
no verdict.

### Minimum track record length (MinTRL)

Bailey and Lopez de Prado (2012), "The Sharpe ratio efficient frontier",
Journal of Risk 15(2):

    MinTRL = 1 + (1 - skew * SR + (kurt - 1) / 4 * SR^2) * (z_0.95 / (SR - SR*))^2

`SR*` is the DSR benchmark (0 for one trial, the expected best of `N`
otherwise). It is the number of observations with the same Sharpe, skewness
and kurtosis that PSR against `SR*` needs to reach 0.95, so
`psr(r, SR*, n_obs=MinTRL) = 0.95` exactly. When `SR <= SR*` no length is
enough (`not reachable`, a fail).

The line is graded on `(available - 1) / (MinTRL - 1)`, where `available` is
`T` (or `T / tau`). Because PSR depends on the length only through
`sqrt(T - 1)`, the ratio equals `(z_DSR / z_0.95)^2`, where `z_DSR` is the
normal quantile of the DSR value. So the ratio is at least 1 exactly when DSR
is at least 0.95, and at least `(z_0.90 / z_0.95)^2 = (1.2816 / 1.6449)^2`,
about 0.607, exactly when DSR is at least 0.90. The caution limit is chosen
that way so the MinTRL line always gives the same verdict as the DSR line and
the two never contradict each other in one report. It adds the answer to "how
much longer would the record need to be?".

Check against the paper's normal case: `SR = 0.1`, `skew = 0`, `kurt = 3`,
`SR* = 0`, 95% gives `1 + 1.005 * (1.6449 / 0.1)^2 = 272.9` observations.

### PBO extras: out-of-sample loss and degradation

From the same 70 CSCV splits (Bailey, Borwein, Lopez de Prado and Zhu 2017,
section on performance degradation): for each split, the version with the best
in-sample Sharpe and its out-of-sample Sharpe.

- `prob_oos_loss`: share of splits in which that version's out-of-sample
  Sharpe is below 0 (it lost money on unseen data).
- `oos_is_ratio`: mean out-of-sample Sharpe of the chosen version divided by
  its mean in-sample Sharpe (only when the in-sample mean is above 0). Near 1:
  the in-sample result held up; near 0 or negative: it did not.
- `degradation_slope`, `degradation_r2`: least-squares fit of out-of-sample on
  in-sample Sharpe across splits. A negative slope is the usual sign of
  selection on noise.

These are written in the PBO sentence and in `detail`; they do not change the
PBO verdict.

### SPA and White's Reality Check (data snooping)

Two or more results only. The benchmark is not trading (return 0 every
period); the null hypothesis is that no saved result has a positive expected
return.

- White (2000), "A reality check for data snooping", Econometrica 68(5):
  statistic `max_k sqrt(T) * mean_k`, every result centred at 0
  (`stats.spa_test(..., method="rc")`).
- Hansen (2005), "A test for superior predictive ability", Journal of Business
  and Economic Statistics 23(4): studentised statistic
  `max(0, max_k sqrt(T) * mean_k / omega_k)`, with `omega_k` the bootstrap
  standard deviation of `sqrt(T) * mean_k`. The consistent p-value (the one
  graded) keeps clearly bad results (t-statistic below `-sqrt(2 log log T)`)
  at their own negative mean under the null, so they do not inflate the
  p-value. `p_lower` and `p_upper` (all results at `min(mean, 0)` / all at 0)
  bracket it.

Resampling: the circular block bootstrap used by the rest of the checkup
(the same rows for every result, so their correlation is kept; the papers use
the stationary bootstrap), the checkup's block length, seed and number of
resamples. A p-value is the share of resamples whose statistic is at least the
observed one. Pure numpy; no extra dependency.

Cross-check: on three fixed-seed cases the Reality Check p-values equal the
non-studentised SPA "upper" p-values of the `arch` package (version 9.0,
circular bootstrap, same block and seed) exactly, and the SPA p-values are
within 0.02 of `arch`'s (`arch`, with its default `nested=False`, studentises
with a kernel estimate of the long-run variance matched to the bootstrap; this
module uses the standard deviation over the resamples). The constants are in `tests/test_stats.py`;
`arch` is not a dependency and is not used in CI.

SPA sees only the saved results. Versions you tried but did not save are
counted by DSR (`--trials`), not by SPA.

## Lines without a verdict (INFO)

- Max drawdown: largest fall of the equity curve from its peak, on log equity.
- Drawdown risk (bootstrap): the same circular block bootstrap as the Sharpe
  interval, applied to the maximum drawdown: the median and the 95th
  percentile over resamples. The order of returns is partly luck; the 95th
  percentile is a drawdown to be ready for. For freqtrade results the equity
  is realised (closed trades only), so real drawdowns can be larger.
- Effective trials: `N / (1 + (N - 1) * rho)` with `rho` the mean pairwise
  correlation of the saved results.

## JSON report

`report.to_json()` in Python, `--json out.json` on the command line
(`--json -` prints the JSON instead of Markdown). Strict JSON: NaN and
infinity are written as `null`; non-ASCII characters are escaped.

`schema_version` is 1. Fields are only added within a schema version; a
renamed or removed field would raise it.

| Field | Meaning |
|---|---|
| `schema_version`, `tool`, `version` | format version, `oss-backtest-kit`, package version |
| `overall` | `pass`, `caution` or `fail` |
| `demo` | true for `--demo` |
| `disclaimer` | the text at the top of every report |
| `described`, `results`, `n_results` | the described result, all result names |
| `n_obs`, `start`, `end`, `periods_per_year` | rows and dates (null when undated) |
| `n_trials`, `trials_given` | N used for DSR and whether it was given |
| `short`, `sparse`, `active` | sample-size flags and the count of non-zero returns |
| `serial_dependence` | `tau`, `n_eff` |
| `bootstrap` | `n_resamples`, `seed`, `block` (requested), `block_used` |
| `basis`, `bases`, `coverage`, `filled` | equity basis, date alignment, filled days |
| `metrics` | list in report order; each has `key`, `label`, `value` (unrounded number or null), `shown` (as in the report), `verdict` (`pass` / `caution` / `fail` / `info`), `text`, `detail` (numbers behind the line) |
| `notes` | the Notes sentences |
| `thresholds` | per key: `pass`, `caution`, `better` (`higher` or `lower`) |
| `min_obs`, `short_obs` | 30 and 180 |

Metric keys: `sharpe`, `max_drawdown`, `drawdown_risk`, `psr`, `dsr`,
`min_trl`, `bootstrap`, `pbo`, `spa`, `n_effective`.

## Exit status

| Status | Meaning |
|---|---|
| 0 | the checkup ran, whatever the verdict (default) |
| 1 | only with `--fail-on caution` or `--fail-on fail`: the checkup ran and the overall verdict reached that level; the reports were still written |
| 2 | a parameter, input or report-writing error; stderr says why |

## References

- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient frontier. Journal of Risk 15(2).
- Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio. Journal of Portfolio Management 40(5).
- Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2017). The probability of backtest overfitting. Journal of Computational Finance 20(4).
- White, H. (2000). A reality check for data snooping. Econometrica 68(5).
- Hansen, P. R. (2005). A test for superior predictive ability. Journal of Business and Economic Statistics 23(4).
- Politis, D. N. and Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In Exploring the Limits of Bootstrap.
