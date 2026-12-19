# Scan report

The scan covers the public files listed in `SHA256SUMS` and the checksum list itself. The scans were rerun for the 0.5.0 release candidate on 2026-12-19 and passed.

Of the 60 public text files in the updated checksum list, 58 are ASCII. The two UTF-8 exceptions are the Chinese translation and the first line of the English README. The checksum list itself is ASCII. The listed binary assets are three PNG and four Feather files. Personal paths, internal materials and credential values: none. Fixture configurations have empty credentials; balances, quantities, prices and strategy parameters belong to the documented invented or dry-run examples, not live accounts. Notebook outputs are empty; PNG chunks contain no metadata.

## 1. Forbidden terms, absolute paths, network and sensitive-looking words

Method: a case-insensitive recursive grep with one pattern per category below. The exact pattern list is kept out of this report on purpose.

Covers: internal project names and markers, local absolute path prefixes, messaging and cloud-provider names, words for keys, passphrases and similar, email addresses and IPv4 addresses.

Result: remaining matches are ordinary code and documentation terms, including `token`, publishing permissions, decorator at-signs, and the blank credential fields in the configuration fixtures.

## 2. Non-English characters

Check: Python regex for CJK ideographs and CJK / full-width punctuation over all public text file contents.

Result: CJK text appears only in `README.zh-CN.md` and the language link on the first line of `README.md`. The English README body, all other listed text files and the checksum list are ASCII. The release hygiene test (`test_b5_2_package_ascii_and_clean`) checks both language links, the English README body, ASCII Python source, CJK characters in the remaining public text and local home-directory paths in both READMEs and the other public text files.

## 3. Data files

Result: source code, documentation, packaging metadata, the licence, the checksum list, one example notebook and three generated PNG pictures, plus eight tiny invented sample files in `tests/data/` (a returns CSV, an equity CSV and six freqtrade-style result files, three of them built by hand after the freqtrade 2021.1 / 2022.1 / 2026.10 source layouts and saying so in a `_fixture_note` field; round numbers on made-up dates, each under 6 KB, no real trades, accounts or balances, and no text copied from the freqtrade sources). There are also two real result sets, each holding the five unedited members (result JSON, config JSON, strategy Python file, and two Feather files) of a zip written by a freqtrade 2026.10 dry-run backtest on public Binance candles with no credentials (provenance in `docs/SPEC_B.md`, "Real result file"): a spot run in `tests/data/real_freqtrade_2026_10/` (152 KB; 99 trades of a small demonstration strategy on a 1000 USDT dry-run wallet) and a futures run in `tests/data/real_freqtrade_2026_10_futures/` (50 KB; 12 trades, 6 short, of a small moving-average strategy on a 1000 USDT dry-run wallet at 2x leverage). Both sets were checked and hold no absolute paths, no account or host names, no key values (the config JSON files have empty `key` and `secret` fields), and no candle data (only trade results, a market-change series and a wallet series). No ledger data.

Pictures (`examples/equity_psr_dsr.png`, `examples/checkup_preview.png`, `docs/social_preview.png`): all three are drawn from a seeded synthetic series. The PNG chunk list was read byte by byte: only the header, the pixel-size chunk, the image data and the end chunk are present, so there is no text, EXIF or software chunk, and the files contain no home-directory path or user name. The picture text contains no non-English characters. The notebook has no stored outputs and no local path.

## 3b. Commit authorship

Check: every commit to be pushed has the project identity (`oss-backtest-kit`, with the GitHub no-reply address of that name) as both author and committer, verified with `git log --format='%an %ae | %cn %ce'`. No personal name or address may appear. The check is run on the public repository before any push.

Result (2026-12-19): the public history and 0.5.0 candidate use the project identity for both author and committer.

## 4. Numeric literals in src/ (other than 0, 1, 2)

Scanned with Python's standard lexer module (the lexer); every numeric literal whose value is not 0, 1 or 2 is listed with file:line. Reviewer notes by group:

- Protocol and unit constants: millisecond conversions (1000, 60000, 3600000, 86400000), 10**12 / 10**15 timestamp unit thresholds, page limit 1000, 65536 read chunk, 64 hex digits, 1024-based size limits.
- Statistical constants: 365.25 days per year, the Euler-Mascheroni constant, the 1.959963984540054 normal quantile for 95%, quantile levels 0.5 / 0.95 / 0.05, default block 5, default resamples 2000, S=8 blocks for CSCV, small epsilons.
- Safety limits: 300 s deadline, 30 s socket timeout, retry and back-off counts, 0.12 s and 0.25 s request pauses, 1920 request-weight budget (80% of a 2400 per minute limit), 61 s wait, 2 GiB free-disk margin.
- Placeholder cost defaults in `engine.py` (fee and slippage for the `base` and `stressed` levels): generic values, to be replaced by the user.
- Checkup and loaders (new in 0.2.0): grade thresholds (0.95 / 0.90 for PSR and DSR, 0.20 / 0.50 for PBO, Sharpe 1.0 / 0.5), observation limits (30 minimum, 180 for a pass), 100 for percent display, bootstrap defaults (2000, block 5), loader safety limits (5 million CSV rows, 128 MiB of freqtrade JSON, a 20-year span limit, 80% date overlap, 16 minimum days), timestamp range 2009 to 2100, 20 names listed in a report; serial dependence: 1.5 for the autocorrelation time below which rows count as independent, 3 as the smallest effective sample, 4 as the fewest bootstrap blocks. They are conventions from the literature or input guards.
- Synthetic demo (new in 0.3.0): seed 0, 40 noise variants, 365 daily observations and scale 0.01; the preview uses the same invented inputs.
- CSV timestamp parsing (0.4.0): integer nanosecond conversion, up to nine fractional digits, and offset minute bounds.
- Checkup additions (0.5.0): MinTRL grade limits 1.0 / (z_0.90 / z_0.95)^2, about 0.607 (record available / needed; computed from the 0.90 and 0.95 normal quantiles so the line matches DSR), SPA p-value limits 0.05 / 0.10, the 0.95 default probability of `stats.min_trl`, 3 as the fewest observations for `min_trl` and `spa_test`, and the bootstrap defaults (2000 resamples, block 5) and S=8 CSCV blocks repeated in `spa_test` and `cscv_detail`; the drawdown risk line reuses the existing bootstrap quantiles.
- Nothing here is a tuned trading parameter.

```
src/oss_backtest_kit/_demo.py:6: 365
src/oss_backtest_kit/_demo.py:6: 40
src/oss_backtest_kit/_demo.py:8: 0.01
src/oss_backtest_kit/_demo.py:15: 40
src/oss_backtest_kit/_disclosure.py:6: 5
src/oss_backtest_kit/_disclosure.py:19: 100
src/oss_backtest_kit/_disclosure.py:42: 10
src/oss_backtest_kit/_disclosure.py:58: 3
src/oss_backtest_kit/checkup.py:37: 0.5
src/oss_backtest_kit/checkup.py:38: 0.95
src/oss_backtest_kit/checkup.py:38: 0.90
src/oss_backtest_kit/checkup.py:39: 0.95
src/oss_backtest_kit/checkup.py:39: 0.90
src/oss_backtest_kit/checkup.py:40: 0.20
src/oss_backtest_kit/checkup.py:40: 0.50
src/oss_backtest_kit/checkup.py:43: 0.90
src/oss_backtest_kit/checkup.py:43: 0.95
src/oss_backtest_kit/checkup.py:44: 0.05
src/oss_backtest_kit/checkup.py:44: 0.10
src/oss_backtest_kit/checkup.py:47: 30
src/oss_backtest_kit/checkup.py:48: 180
src/oss_backtest_kit/checkup.py:49: 30
src/oss_backtest_kit/checkup.py:226: 100
src/oss_backtest_kit/checkup.py:229: 100
src/oss_backtest_kit/checkup.py:230: 100
src/oss_backtest_kit/checkup.py:236: 0.999
src/oss_backtest_kit/checkup.py:236: 100
src/oss_backtest_kit/checkup.py:267: 4
src/oss_backtest_kit/checkup.py:277: 100
src/oss_backtest_kit/checkup.py:277: 100
src/oss_backtest_kit/checkup.py:280: 100
src/oss_backtest_kit/checkup.py:280: 100
src/oss_backtest_kit/checkup.py:303: 1e-12
src/oss_backtest_kit/checkup.py:306: 100
src/oss_backtest_kit/checkup.py:317: 4
src/oss_backtest_kit/checkup.py:353: 100
src/oss_backtest_kit/checkup.py:393: 2000
src/oss_backtest_kit/checkup.py:393: 5
src/oss_backtest_kit/checkup.py:421: 3.0
src/oss_backtest_kit/checkup.py:452: 0.05
src/oss_backtest_kit/data/__main__.py:63: 4
src/oss_backtest_kit/data/_http.py:59: 64
src/oss_backtest_kit/data/_http.py:59: 1024
src/oss_backtest_kit/data/_http.py:59: 1024
src/oss_backtest_kit/data/_http.py:60: 300.0
src/oss_backtest_kit/data/_http.py:60: 30.0
src/oss_backtest_kit/data/_http.py:60: 4
src/oss_backtest_kit/data/_http.py:76: 443
src/oss_backtest_kit/data/_http.py:90: 404
src/oss_backtest_kit/data/_http.py:92: 300
src/oss_backtest_kit/data/_http.py:92: 400
src/oss_backtest_kit/data/_http.py:94: 429
src/oss_backtest_kit/data/_http.py:94: 500
src/oss_backtest_kit/data/_http.py:100: 200
src/oss_backtest_kit/data/_http.py:101: 300
src/oss_backtest_kit/data/_http.py:101: 400
src/oss_backtest_kit/data/_http.py:108: 65536
src/oss_backtest_kit/data/archive.py:34: 1024
src/oss_backtest_kit/data/archive.py:34: 3
src/oss_backtest_kit/data/archive.py:35: 1024
src/oss_backtest_kit/data/archive.py:35: 3
src/oss_backtest_kit/data/archive.py:88: 12
src/oss_backtest_kit/data/archive.py:132: 100
src/oss_backtest_kit/data/archive.py:147: 10
src/oss_backtest_kit/data/archive.py:147: 15
src/oss_backtest_kit/data/archive.py:148: 1000
src/oss_backtest_kit/data/archive.py:149: 10
src/oss_backtest_kit/data/archive.py:149: 12
src/oss_backtest_kit/data/archive.py:149: 1000
src/oss_backtest_kit/data/archive.py:151: 1000
src/oss_backtest_kit/data/archive.py:231: 0o600
src/oss_backtest_kit/data/archive.py:260: 4096
src/oss_backtest_kit/data/archive.py:321: 0.12
src/oss_backtest_kit/data/archive.py:352: 4
src/oss_backtest_kit/data/archive.py:352: 5
src/oss_backtest_kit/data/check.py:21: 60000
src/oss_backtest_kit/data/check.py:21: 3600000
src/oss_backtest_kit/data/check.py:21: 86400000
src/oss_backtest_kit/data/check.py:21: 7
src/oss_backtest_kit/data/check.py:21: 86400000
src/oss_backtest_kit/data/check.py:34: 1000
src/oss_backtest_kit/data/check.py:34: 10
src/oss_backtest_kit/data/check.py:34: 15
src/oss_backtest_kit/data/check.py:88: 6
src/oss_backtest_kit/data/check.py:88: 6
src/oss_backtest_kit/data/check.py:113: 3600000.0
src/oss_backtest_kit/data/rest_tail.py:27: 1920
src/oss_backtest_kit/data/rest_tail.py:40: 0.25
src/oss_backtest_kit/data/rest_tail.py:51: 61
src/oss_backtest_kit/data/rest_tail.py:61: 1000
src/oss_backtest_kit/data/rest_tail.py:62: 1000
src/oss_backtest_kit/data/rest_tail.py:96: 6
src/oss_backtest_kit/data/rest_tail.py:122: 1000
src/oss_backtest_kit/engine.py:68: 0.0004
src/oss_backtest_kit/engine.py:68: 0.0002
src/oss_backtest_kit/engine.py:69: 0.0010
src/oss_backtest_kit/engine.py:69: 0.0005
src/oss_backtest_kit/engine.py:88: 365.25
src/oss_backtest_kit/engine.py:88: 86400000.0
src/oss_backtest_kit/engine.py:187: 1000
src/oss_backtest_kit/engine.py:215: 1e-9
src/oss_backtest_kit/engine.py:306: 1000
src/oss_backtest_kit/engine.py:306: 10
src/oss_backtest_kit/engine.py:306: 15
src/oss_backtest_kit/engine.py:333: 5
src/oss_backtest_kit/engine.py:399: 4
src/oss_backtest_kit/engine.py:404: 4
src/oss_backtest_kit/engine.py:406: 3
src/oss_backtest_kit/engine.py:408: 3
src/oss_backtest_kit/loaders/_series.py:60: 1230768000
src/oss_backtest_kit/loaders/_series.py:60: 4102444800
src/oss_backtest_kit/loaders/_series.py:61: 1970
src/oss_backtest_kit/loaders/_series.py:62: 1_000_000_000
src/oss_backtest_kit/loaders/_series.py:63: 86_400
src/oss_backtest_kit/loaders/_series.py:100: 3600
src/oss_backtest_kit/loaders/_series.py:100: 60
src/oss_backtest_kit/loaders/_series.py:101: 1000
src/oss_backtest_kit/loaders/_series.py:104: 1000
src/oss_backtest_kit/loaders/_series.py:111: 1000
src/oss_backtest_kit/loaders/_series.py:111: 1000
src/oss_backtest_kit/loaders/_series.py:112: 1_000_000
src/oss_backtest_kit/loaders/_series.py:131: 9
src/oss_backtest_kit/loaders/_series.py:141: 59
src/oss_backtest_kit/loaders/_series.py:143: 60
src/oss_backtest_kit/loaders/csvload.py:15: 5_000_000
src/oss_backtest_kit/loaders/freqtrade_results.py:21: 128
src/oss_backtest_kit/loaders/freqtrade_results.py:21: 1024
src/oss_backtest_kit/loaders/freqtrade_results.py:21: 1024
src/oss_backtest_kit/loaders/freqtrade_results.py:22: 366
src/oss_backtest_kit/loaders/freqtrade_results.py:22: 20
src/oss_backtest_kit/loaders/freqtrade_results.py:172: 1e-6
src/oss_backtest_kit/loaders/freqtrade_results.py:172: 1e-6
src/oss_backtest_kit/loaders/matrix.py:11: 16
src/oss_backtest_kit/loaders/matrix.py:12: 0.8
src/oss_backtest_kit/loaders/matrix.py:86: 100
src/oss_backtest_kit/loaders/matrix.py:86: 100
src/oss_backtest_kit/report.py:23: 20
src/oss_backtest_kit/report.py:77: 100.0
src/oss_backtest_kit/report.py:77: 3
src/oss_backtest_kit/report.py:77: 4
src/oss_backtest_kit/report.py:77: 5
src/oss_backtest_kit/report.py:205: 3
src/oss_backtest_kit/report.py:205: 4
src/oss_backtest_kit/report.py:205: 5
src/oss_backtest_kit/stats.py:26: 0.5772156649015329
src/oss_backtest_kit/stats.py:27: 365.25
src/oss_backtest_kit/stats.py:28: 1.5
src/oss_backtest_kit/stats.py:57: 16
src/oss_backtest_kit/stats.py:99: 3
src/oss_backtest_kit/stats.py:114: 3
src/oss_backtest_kit/stats.py:125: 3
src/oss_backtest_kit/stats.py:126: 4
src/oss_backtest_kit/stats.py:132: 1e-12
src/oss_backtest_kit/stats.py:132: 4.0
src/oss_backtest_kit/stats.py:142: 0.95
src/oss_backtest_kit/stats.py:164: 3
src/oss_backtest_kit/stats.py:227: 3
src/oss_backtest_kit/stats.py:247: 8
src/oss_backtest_kit/stats.py:266: 8
src/oss_backtest_kit/stats.py:272: 8
src/oss_backtest_kit/stats.py:301: 4
src/oss_backtest_kit/stats.py:311: 1e-12
src/oss_backtest_kit/stats.py:325: 0.5
src/oss_backtest_kit/stats.py:333: 3
src/oss_backtest_kit/stats.py:350: 2000
src/oss_backtest_kit/stats.py:395: 3
src/oss_backtest_kit/stats.py:396: 5
src/oss_backtest_kit/stats.py:400: 3
src/oss_backtest_kit/stats.py:401: 3
src/oss_backtest_kit/stats.py:436: 1.959963984540054
src/oss_backtest_kit/stats.py:443: 4.0
src/oss_backtest_kit/stats.py:447: 2000
src/oss_backtest_kit/stats.py:447: 5
src/oss_backtest_kit/stats.py:481: 0.5
src/oss_backtest_kit/stats.py:481: 0.95
src/oss_backtest_kit/stats.py:482: 0.05
src/oss_backtest_kit/stats.py:482: 0.5
src/oss_backtest_kit/stats.py:492: 2000
src/oss_backtest_kit/stats.py:492: 5
src/oss_backtest_kit/stats.py:492: 0.95
src/oss_backtest_kit/stats.py:530: 3
```
