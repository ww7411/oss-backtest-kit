# Real freqtrade futures export: compatibility checkup

This example reads the existing, unedited freqtrade 2026.10 futures result in
`tests/data/real_freqtrade_2026_10_futures/`. It contains long and short trades.
Only this version and fixture are verified here; see [format and provenance details](../docs/SPEC_B.md).

From the repository root, with numpy and scipy already installed, run offline:

```bash
PYTHONPATH=src python -m oss_backtest_kit.checkup \
    tests/data/real_freqtrade_2026_10_futures/backtest-result-2026-11-24_03-53-16.json \
    --report freqtrade-checkup.md --html freqtrade-checkup.html
```

No freqtrade installation, new backtest or data download is needed. Read the
terminal report or open `freqtrade-checkup.html` locally. Existing output files are overwritten.
Use new output filenames or an empty output directory to protect previous reports.
Exit code 0 means the report was generated, including when its verdict is FAIL.

Expected report excerpt:

```text
Overall: **FAIL** (the worst verdict below).
- Observations: 43 returns (2026-10-10 to 2026-11-21)
| PBO (backtest overfitting) | n/a | INFO | Needs two or more results (one per parameter set) to estimate. |
```

There are **43 daily returns**, including zero-return days with no closed trade.
Single-result PBO is **n/a**: it needs multiple candidates over a common period.
The total search count is unknown here, so the command omits `--trials`; the
report uses 1 by default and warns that no deflation was applied. For your own
results, supply the actual total tried, including discarded and unsaved versions.

Drawdown is based on **realised equity from closed trades**. Open positions are
not marked to market; losses while a trade is open are invisible, so actual
drawdown during the trade can be larger. This short sample demonstrates file
compatibility, not strategy quality. No real-market chart is generated or published.
