English: [README.md](README.md)
# oss-backtest-kit

**直接读取 freqtrade 结果或 CSV（逗号分隔值）文件，为已有回测做过拟合体检（overfitting checkup）。**

![过拟合体检报告：合成数据演示，总评 FAIL（未通过），PSR（概率夏普比率）0.950，DSR（去偏夏普比率）0.297，PBO（回测过拟合概率）0.79](https://raw.githubusercontent.com/ww7411/oss-backtest-kit/main/examples/checkup_preview.png)

[阅读完整示例报告](https://github.com/ww7411/oss-backtest-kit/blob/main/examples/checkup_sample.md)，查看每项检查、解释和阈值。**这是合成数据演示，不是交易结果。** 在 40 个纯噪声版本中，表现最好的版本年化 Sharpe（夏普比率）为 1.66，PSR（概率夏普比率）为 0.950。DSR（去偏夏普比率）降至 0.297，因为它计入了全部 40 次尝试。PBO（回测过拟合概率）为 0.79，总评为 FAIL（未通过）。

## 30 秒上手

安装已发布的版本，即可生成合成数据演示报告。无需准备结果文件，也无需安装 matplotlib。

```bash
python -m pip install oss-backtest-kit==0.4.0
python -m oss_backtest_kit.checkup --demo --html report.html
```

在本地打开 `report.html` 即可查看。也可以用三行 Python 打印同一份报告。

```python
from numpy.random import default_rng
from oss_backtest_kit.checkup import checkup
print(checkup(default_rng(0).normal(0, 0.01, (365, 40)), n_trials=40).to_markdown())
```

已经有自己的回测结果？把 `my_result.zip` 换成你的结果文件或文件夹。**`--trials 20` 中的 20 只是示例，请填入实际试过的版本总数，包括没有保存的版本。**

```bash
python -m oss_backtest_kit.checkup my_result.zip --trials 20 --html report.html
```

在本地打开 `report.html`。如果输入是 CSV，在同一条命令中填入 CSV 路径即可。体检不会下载任何内容，也无需账号。详见下文的[回测结果输入速查](#回测结果输入速查)。

想用 Colab？[运行快速入门笔记本](https://colab.research.google.com/github/ww7411/oss-backtest-kit/blob/main/examples/quickstart.ipynb)，安装 0.4.0 后，先查看合成数据的体检报告，再学习回测引擎教程。

要查看真实导出文件的例子，可以[复现 freqtrade 2026.10 期货回测体检](https://github.com/ww7411/oss-backtest-kit/blob/main/examples/freqtrade_checkup.md)。其中有 43 个日收益率，单份结果的 PBO 显示为 `n/a`，回撤按已实现净值计算。

### 回测结果输入速查

- **freqtrade** 请选择实际存放结果的 `backtest-result-*.zip`，它位于 `user_data/backtest_results/` 目录中。旧版导出则选择结果 `.json` 文件。保留 zip 的原文件名。不要选 `.last_result.json`、`*.meta.json`、`*_config.json`、策略参数文件或 Hyperopt 输出。如果一个文件包含多个策略，加上 `--strategy NAME`。回撤仅按已平仓交易的已实现净值计算，不计未平仓头寸的亏损。
- **CSV** 只需表头和两列，即下例中的 `date,return` 或 `date,equity`。日期使用 UTC（协调世界时），按 ISO 格式表示并依日期排序。收益率用小数表示，**0.01 = 1%**，不能把 1 填作百分之一。净值是账户价值，不是百分比。每个文件只用一种格式。

```csv
date,return
2024-01-01,0.01
2024-01-02,-0.005
```

```csv
date,equity
2024-01-01,1000
2024-01-02,1010
2024-01-03,1004.95
```

以上片段仅用于说明格式。**少于 30 个日收益率的输入会被拒绝。** 请至少提供 30 个日收益率，或 31 个每日净值点。同一天有多行记录，也只算一天。少于 180 个观测值无法通过体检。若存在序列依赖，有效样本量还会更小。

- **`--trials`** 应计入试过的每个版本，包括已丢弃或未保存的版本。仅数已保存的文件可能低估尝试次数。未提供总数时，总评最高为 CAUTION（需谨慎）。
- **PBO** 需要多份覆盖同一时期的候选结果，且至少有 30 个共同日期的日收益率。将各版本的结果各存为一个文件，放入同一文件夹，以该文件夹为输入。只有一份结果时，PBO 显示为 `n/a`。
- **退出码** `0` 表示已生成报告，即使总评为 FAIL 也是如此。`2` 表示参数、输入或报告写入出错，也包括输入数据不足。具体原因见 stderr（标准错误输出）。从 0.5.0 起，加 `--fail-on fail`（或 `caution`）时，总评为 FAIL（或 CAUTION 及更差）会以 `1` 退出，方便 CI 使用；不加此选项时退出码不变。

[![CI](https://github.com/ww7411/oss-backtest-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/ww7411/oss-backtest-kit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/oss-backtest-kit.svg)](https://pypi.org/project/oss-backtest-kit/)
[![Python versions](https://img.shields.io/pypi/pyversions/oss-backtest-kit.svg)](https://pypi.org/project/oss-backtest-kit/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/ww7411/oss-backtest-kit/blob/main/LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ww7411/oss-backtest-kit/blob/main/examples/quickstart.ipynb)

## 主要特点

- **内置过拟合检查。** Deflated Sharpe Ratio、Probabilistic Sharpe Ratio 和 Probability of Backtest Overfitting（采用 CSCV，即组合对称交叉验证）等指标帮助你结合试过的版本数解读结果，更容易在投入资金之前识别碰巧表现良好的曲线。
- **数据可核验。** 每个 Binance（币安）公共归档文件在保存前都与其公布的 SHA-256 校验和核对。文件清单记录已有文件，K 线（bar）的缺口和重复项会明确报告，不会被悄悄填补。
- **避免前视偏差（look-ahead bias）。** 引擎在每根 K 线收盘时调用策略，策略只能看到截至该时刻的 K 线。订单在下一根 K 线开盘时成交，计入滑点和手续费。
- **检验成本的影响。** 引擎计入永续合约资金费用，并提供 `stressed` 成本档位，便于检查成交条件变差后策略是否仍有优势。
- **小巧易读。** 纯 Python 实现，仅依赖 numpy 和 scipy。测试全部离线运行，无需账号、API 密钥或付费数据。
- 代码采用 **MIT 许可证**。市场数据另有条款，详见下文。

## 适用人群

适合自己用 Python 编写策略、希望快速而审慎地复核回测结果的独立研究者和学生。本工具不是交易机器人，不会下单，也不连接任何交易所账户。

## 工具包组成

这是一套用于研究加密资产策略的小型工具包，分为四部分。

1. **多重检验统计**（`oss_backtest_kit.stats`）提供 Sharpe、Probabilistic Sharpe Ratio（PSR）、Deflated Sharpe Ratio（DSR）、Minimum Track Record Length（MinTRL，最短记录长度）、Probability of Backtest Overfitting（CSCV）、Hansen SPA 检验和 White Reality Check、有效试验次数、circular block bootstrap（循环分块自助法）和 Wilson 区间。
2. **公共数据下载与校验**（`oss_backtest_kit.data`）获取 Binance 公共归档文件，逐个核对已公布的 SHA-256 校验和，记录文件清单，并检查 K 线是否连续。REST 辅助工具可将最近几天的数据导出为单独的 CSV 文件，回测引擎不读取这些文件。
3. **由配置驱动的简易回测引擎**（`oss_backtest_kit.engine`）用于永续合约投资组合，包含资金费用和两档成本模型。
4. **过拟合体检**（`oss_backtest_kit.checkup`，读取器位于 `oss_backtest_kit.loaders`）读取其他工具的回测结果（freqtrade 结果文件、CSV 或数组），生成 Markdown 或 HTML 报告。

## 免责声明

本项目**仅供研究和教学使用**，**不构成投资建议**。本项目**不提供任何形式的担保**，使用风险**由你自行承担**。**回测结果不等于实盘结果**。历史或模拟表现对未来结果的说明十分有限，交易可能导致亏损。

## 项目状态

0.5.0 是候选发布版本。0.4.0 已在 PyPI 发布；JSON 报告、`--fail-on` 以及 MinTRL、SPA、回撤风险三行需要 0.5.0。项目持续维护，欢迎提交错误报告和 pull request（拉取请求）。在 1.0 之前，API 仍可能变动。详见 [CHANGELOG.md](https://github.com/ww7411/oss-backtest-kit/blob/main/CHANGELOG.md)。

## 环境要求与安装

- Python 3.9 或更高版本，依赖 numpy 和 scipy（以下安装步骤会自动安装）。
- 仅下载数据时需要联网，其余功能和测试均可离线运行。
- 需要一些 Python 基础。你需要把策略写成一个简短的 Python 函数。

```
git clone https://github.com/ww7411/oss-backtest-kit.git
cd oss-backtest-kit
pip install -e .
```

测试使用 pytest，请先安装测试所需的可选依赖（`pip install -e ".[test]"`）。统计、引擎和数据模块的测试文件也可直接用 `python3` 运行。

## 快速入门

运行以下命令可下载公共数据。只有运行命令才会下载，输出文件夹可自行选择。

```
python -m oss_backtest_kit.data archive --kinds klines,fundingRate --symbols BTCUSDT \
    --interval 1d --from 2024-01 --to 2024-06 --out ./market_data
python -m oss_backtest_kit.data check --out ./market_data \
    --kind klines --symbol BTCUSDT --interval 1d
```

支持的数据类型有 `klines`（需要 `--interval`）、`markPriceKlines`、`indexPriceKlines`、`premiumIndexKlines`、`fundingRate` 和 `metrics`。校验失败的文件不会保存，也不会记入清单。已有文件绝不覆盖。可用 `rest` 子命令导出尚未归档的近期 K 线，它会在 `<out>/rest/` 下写入独立的 CSV 文件，供查看或自行合并。这些文件不计入清单，`load_market_data` 也不读取它们，因此回测止于最后一个归档文件。

运行均线交叉示例。示例使用合成数据，无需下载。

```
python3 examples/ma_crossover.py
```

![9 个版本中表现最好的版本的净值曲线，PSR 和 DSR 由本库计算；使用合成数据，并非交易结果](https://raw.githubusercontent.com/ww7411/oss-backtest-kit/main/examples/equity_psr_dsr.png)

*本例使用合成数据，并非交易结果。9 个均线版本中，表现最好的版本平均收益率略高于零（Sharpe 略为正，PSR 为 0.53），但由于波动拖累复利增长，期末净值（0.97）仍略低于起点。计入这 9 次尝试后，DSR 为 0.07，因此没有证据表明这个结果来自策略能力。用 `examples/equity_psr_dsr.py` 可复现此例。*

绘制上述引擎示例图需要 matplotlib，它是可选依赖，运行引擎本身无需安装。

```
pip install -e ".[examples]"
python3 examples/equity_psr_dsr.py
```

也可以[在 Colab 中打开快速入门笔记本](https://colab.research.google.com/github/ww7411/oss-backtest-kit/blob/main/examples/quickstart.ipynb)，先看合成数据体检报告，再学习这个引擎教程。安装需要联网，计算过程不下载数据。

使用统计模块：

```python
import numpy as np
from oss_backtest_kit import stats

returns = np.random.default_rng(0).normal(0.0005, 0.01, 500)
print(stats.psr(returns))                                # P(true Sharpe > 0)
value, benchmark, var = stats.dsr(returns, n_trials=20,  # penalise 20 tries
                                  trial_sharpes=[0.01, 0.03, 0.02])
print(stats.wilson(7, 50))                               # 95% interval for 7/50
```

在自己下载的数据上运行回测：

```python
from oss_backtest_kit.engine import EngineConfig, load_market_data, run_backtest

data = load_market_data("./market_data", ["BTCUSDT"], interval="1d")
cfg = EngineConfig(symbols=["BTCUSDT"], max_leverage=1.0, rebalance_threshold=0.02)

def strategy(t, history):          # called at the close of bar t, sees bars 0..t only
    return {"BTCUSDT": 1.0}        # sum(|weights|) must not exceed max_leverage

result = run_backtest(data, strategy, cfg, cost_level="stressed")
print(result.summary())            # result.returns feeds stats.psr / stats.dsr
```

## 过拟合体检：这次回测是否过拟合？

体检读取你已经用本工具包或其他工具跑出的回测结果，回答一个问题：这份成绩有多大可能只是反复尝试多个版本后碰巧得到的？体检只依赖 numpy 和 scipy，可离线运行，不会安装或导入生成结果的其他工具。

可以先用合成数据试跑，其中一组过拟合，一组稳健，无需下载。

```
python3 examples/checkup_demo.py
```

在命令行中检查自己的回测结果：

```
python -m oss_backtest_kit.checkup <result file or folder> --trials N [--report out.md] [--html out.html] [--json out.json] [--fail-on fail]
```

如果读取器提示需要更多信息，可通过选项补充。freqtrade 文件包含多个策略时用 `--strategy NAME`，文件未注明初始余额时用 `--starting-balance X`。对于 CSV 文件，可使用 `--time-col NAME`、`--value-col NAME` 和 `--kind returns|equity`。输入文件夹时，会读取其中每个文件的每个策略。

- 可输入 freqtrade 回测结果（`.json` 或 `.zip`）。根据格式文档和测试样例，支持 freqtrade 2021.1 至 2026.10 的格式。仅对 freqtrade 2026.10 这一个版本用真实结果做过验证，包括一次现货回测和一次含多空交易的期货回测（`tests/data/real_freqtrade_2026_10/`、`tests/data/real_freqtrade_2026_10_futures/`）。具体验证范围见 `docs/SPEC_B.md`。也可输入含日期列和收益率列（或净值曲线）的 CSV，或输入文件夹，其中每组参数对应一个这样的文件。在 Python 中，还可传入 NumPy 数组或 pandas Series（pandas 为可选依赖，工具包本身从不导入它）。
- `--trials N` 表示实际试过的版本总数，**包括没有保存的版本**。省略此项时，会使用结果文件数，报告会注明这一点。N 过小会让 DSR 对多次尝试的惩罚过轻。只有一份结果且未给出 `--trials` 时，无法做去偏调整，DSR 一栏会注明无法判断，总评最高为 CAUTION。只有确实只试过一个版本时，才应传入 `--trials 1`。有多份结果但未给出 `--trials` 时，结果数量只是尝试次数的下限，因此总评同样最高为 CAUTION。
- 当相邻日期的收益率存在依赖关系（例如连续多天的值相近）时，数据提供的证据少于行数所暗示的证据。报告会在 `Serial dependence`（序列依赖）一项中估算多少行才相当于一个独立观测值，并以这个有效样本量评定 PSR、DSR、样本量规则和 bootstrap（自助法）的结果。
- 有两份或更多结果时，报告还会给出 PBO（Probability of Backtest Overfitting，并说明选中的版本在未见过的那一半数据上亏钱的比例）和 SPA 检验（Hansen 的数据窥探检验：保存的结果中最好的那个，会不会只是运气？）。Sharpe、PSR、DSR 和自助法各栏描述的都是 Sharpe 最高的那个版本，或你通过 `--select` 指定的版本。
- MinTRL（最短记录长度）表示：Sharpe 如此的一段记录，在去偏后要达到 95% 置信度需要多少个观测值。它的结论总与 DSR 一致，回答"还需要多长的记录"。回撤风险（INFO）是自助法重抽样下最大回撤的中位数和第 95 百分位数。
- `--json out.json` 会同时把报告写成 JSON（`--json -` 则改为在屏幕上输出 JSON，不输出 Markdown）。字段说明、全部公式和参考文献见 [docs/METHODS.md](https://github.com/ww7411/oss-backtest-kit/blob/main/docs/METHODS.md)。
- 退出状态 0 表示体检已运行，无论结论如何。2 表示无法检查输入，具体原因见 stderr。加 `--fail-on fail`（或 `--fail-on caution`）时，总评为 FAIL（或 CAUTION、FAIL）则退出状态为 1，报告照常写出。默认的 `--fail-on never` 保持 0。

阅读报告时，每一行都有文字结论和一句说明。结论包括 PASS（通过）、CAUTION（需谨慎）、FAIL（未通过），回撤等事实性信息则标记为 INFO（信息）。每份报告底部都会列出阈值。如果试过多个版本，请先读 DSR 和 PBO 两行。PSR 和自助法区间均未针对择优选取版本做校正。少于 180 个观测值一定无法通过，少于 30 个则拒绝检查。报告也会给出备注，例如指出数据并非按日记录，或观测非常稀疏。

在 Python 中调用：

```python
from oss_backtest_kit.checkup import checkup

report = checkup("./results_folder", n_trials=25)
print(report.overall)            # "pass", "caution" or "fail": the worst line
print(report.to_markdown())      # or report.to_html() for one self-contained file
```

在 CI（GitHub Actions）中，保存的结果未通过体检时让任务失败：

```yaml
- run: python -m pip install oss-backtest-kit==0.5.0
- run: python -m oss_backtest_kit.checkup results/ --trials 30 --json checkup.json --fail-on fail
```

### 从其他工具迁移

每份结果导出一个 CSV（`date,equity` 或 `date,return`），然后对这个文件或装有这些文件的文件夹运行体检。`--trials` 填你试过的全部版本数。

backtesting.py（用 backtesting 0.6.6 测试过）：净值曲线在 `stats["_equity_curve"]` 中。取每天最后一个值，没有 K 线的日子沿用前一天的值，使各点间隔均匀：

```python
stats = Backtest(data, MyStrategy, cash=10_000, commission=.002).run()
equity = stats["_equity_curve"]["Equity"].resample("D").last().ffill()
equity.rename("equity").to_csv("equity.csv", index_label="date")
```

做参数扫描时，对每个版本调用 `bt.run(**params)`，把每条曲线写到同一文件夹下各自的文件中（`results/sma_5_20.csv` 等）。

backtrader（用 backtrader 1.9.78.123 测试过）：在 `run()` 之前加上 `TimeReturn` 分析器，再保存它的日收益率：

```python
cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="daily", timeframe=bt.TimeFrame.Days)
strat = cerebro.run()[0]
returns = pd.Series(strat.analyzers.daily.get_analysis())
returns.rename("return").to_csv("returns.csv", index_label="date")
```

freqtrade：直接传入结果 zip（见上面的速查）。要检查策略有没有前视偏差（look-ahead），请用 freqtrade 自带的 `lookahead-analysis` 命令；本体检不检测前视偏差。

其他工具（vectorbt、zipline、电子表格）：任何按日的 `date,equity` 或 `date,return` CSV 都可以；这些没有测试过。

**这项体检只能降低将过拟合的回测策略投入使用的风险，不能证明策略会赚钱。** 即使每一项检查都通过，实盘仍可能亏损。各项阈值只是惯例，不提供任何保证。详见[免责声明](#免责声明)。

## 模块

| 模块 | 用途 |
| --- | --- |
| `stats` | PSR、DSR、MinTRL、PBO（CSCV）、SPA / Reality Check、有效试验次数、分块自助法、Wilson 区间 |
| `data.archive` | 下载归档、验证校验和、记录文件清单，以独占创建方式写入新文件 |
| `data.rest_tail` | 从公共 REST 端点获取近期已收盘的 K 线及资金费率 |
| `data.check` | 校验清单中的 SHA，检测缺口和重复项 |
| `engine` | 配置、市场数据加载器、回测循环、结果摘要 |
| `loaders` | 将回测结果（freqtrade 结果文件、CSV、数组或结果文件夹）读为日收益率 |
| `checkup` | 过拟合体检及其命令行入口，由 `report` 生成 Markdown 或 HTML 报告 |

数据客户端每项任务只允许访问一个主机，仅使用 HTTPS，忽略环境中的代理设置，拒绝重定向，限制响应大小和时间，并在磁盘可用空间不足时停止。

## 测试

```
pip install -e ".[test]"
python3 -m pytest
```

所有测试均使用合成数据和模拟网络响应，离线运行。

## 已知局限

- 引擎根据 OHLC（开盘、最高、最低、收盘价）K 线模拟成交。在一根 K 线收盘时作出决策，在下一根 K 线开盘时成交，计入滑点和按比例收取的手续费。实际成交取决于订单簿、延迟和订单大小。
- 在每个资金费结算时点，按持仓量 × 价格 × 资金费率计算资金费用，其中价格取该时点所在 K 线的开盘价。模型只处理净值归零后停止的情形，不另行模拟保证金、强平及交易所规则。按有限责任处理，头寸在该根 K 线收盘时平仓，超出零净值的亏损记为 `ruin_shortfall`，因此 `sum(pnl_by_symbol) + ruin_shortfall` 等于净值的变化量。
- 存在 survivorship bias（幸存者偏差）。你选择的交易标的是今天仍然存在的标的。已经退市的标的需要自行添加才会被纳入。
- 默认成本档位（`base` 和 `stressed`）中的数值仅为占位值，并非针对任何交易场所的估算。请自行设定。
- 统计方法假设收益率序列是有代表性的样本。PSR、DSR 和 PBO 能降低过拟合风险，但无法消除它。

## 数据条款

本工具包**仅分发代码，绝不附带市场行情数据**（既无 K 线，也无逐笔行情）。有一项例外需要说明：`tests/data/real_freqtrade_2026_10/` 和 `tests/data/real_freqtrade_2026_10_futures/` 保存了两次小规模 freqtrade 回测（一次现货、一次期货）的结果文件，供测试使用。其中包含演示策略基于交易所公开 K 线计算得到的交易记录，以及由这些数据派生的市场变动序列和钱包序列，没有原始 K 线。如果你要重新分发本包，对这些文件存有疑虑，请删除这两个文件夹。工具包从两个来源下载数据，两者适用**不同的条款**。本文不构成法律意见。下载、使用或分享任何数据前，请自行阅读现行条款。

**1. 来自 `data.binance.vision` 的归档文件**（`archive` 子命令）。`binance/binance-public-data` 仓库（<https://github.com/binance/binance-public-data>）介绍了这些文件。仓库的 `TERMS_AND_CONDITIONS.md` 声明采用 CC BY-NC-SA 4.0 许可证（<https://creativecommons.org/licenses/by-nc-sa/4.0/>）。我们对该许可证的理解如下。

- **Attribution（署名）**：分享数据或任何衍生成果（清洗后的文件、汇总表、公开发表的数据图表）时，须注明来源，提供许可证链接，并说明是否做过修改。
- **NonCommercial（非商业性使用）**：不得将数据用于商业用途。
- **ShareAlike（相同方式共享）**：分享基于这些数据派生的数据时，须采用相同的许可证。

**2. 来自 `fapi.binance.com` REST API 的近期数据**（`rest` 子命令）。这些数据**不在**上述归档许可证的覆盖范围内，适用交易所自己的 API 和网站使用条款。本项目**未审阅**这些条款，也不对其允许的用途作出任何声明。使用或分享 REST 数据前，请自行查阅相关条款。

遵守每个数据来源的条款和交易所规则，是你个人的责任。

## 许可证

代码采用 MIT 许可证，详见 [LICENSE](https://github.com/ww7411/oss-backtest-kit/blob/main/LICENSE)。该许可证仅覆盖本项目代码，不适用于你用它下载的任何市场数据（参见上文的数据条款）。
