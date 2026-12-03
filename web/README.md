---
title: 回测过拟合体检
emoji: 🔎
sdk: docker
app_port: 8501
pinned: false
---

上传 freqtrade 的 zip / json 或常见收益、净值 CSV，或点击“跑演示”查看合成样例。
界面默认中文，可切换英文；报告沿用主包英文格式，并可下载独立 HTML。

本体检只能降低把过拟合回测当真的风险，不能证明策略会赚钱。
仅供研究与教育，不构成投资建议；历史或模拟表现不能保证实盘结果。

版本数请包含所有尝试（包括未保存的版本）；留空使用文件里的结果数。
仅接受由数字组成且 ≥1 的正整数；1.9、1e3、0、负数、字母均会报错，不开始分析。
单个上传最多 20 MiB；zip 结果成员只支持 deflate 或未压缩存储。
多策略文件需填写策略名，CSV 则留空。至少需要 30 个日收益或 31 天净值。
上传管理器在内存中保留原件，不写入磁盘；体检结束或会话结束即释放。
本页部署在 Streamlit Community Cloud，上传的文件会经过它的服务器；请勿上传含敏感信息的文件。
分析时会使用临时文件，调用结束即清理。
分析成功、失败或版本数校验失败后都会清空上传管理器，并递增会话计数器、更换上传控件 key、rerun；
原始上传不存进自定义会话状态。报告 Markdown、HTML 和安全错误提示保留在
st.session_state，供本次会话展示和下载。修改输入后需重新选择文件并体检。

## 本地运行（使用仓库 src）

本机已有依赖时，从仓库根目录进入 web 后运行；不需要安装本仓库的包：

```bash
cd web
PYTHONPATH=../src:. python3 -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8765
```

打开 `http://127.0.0.1:8765`；结束后按 Ctrl-C 关闭服务。
`.streamlit/config.toml` 的 `[server] maxUploadSize = 20` 将 HTTP 上传上限设为
20 MiB；控件和 core 也各检查 20 MiB。从 web 启动才能读取这份项目配置。
依赖为 `streamlit>=1.53,<2`（上传限额参数从 1.53 起）和 `oss-backtest-kit==0.4.0`。
回到仓库根目录后，先安装验收依赖（AppTest 上传支持需要 Streamlit ≥1.56），再验收：

```bash
pip install -r web/requirements-dev.txt
PYTHONPATH=src:web python3 -m pytest web/tests tests -q
```

## Hugging Face Spaces 部署步骤（仅说明，本任务不执行）

1. 确认 `oss-backtest-kit==0.4.0` 已在包索引发布，再创建使用 Docker 模板的 Space。
2. 把 web/ 目录内容作为 Space 根目录上传，另需 core.py 与 app.py 同目录。
   完整部署文件清单：`README.md`、`Dockerfile`、`app.py`、`core.py`、
   `requirements.txt`、`.streamlit/config.toml`（须包含隐藏目录）。
   使用仓库中现有的 web/core.py；无需上传 tests、主仓库 src 或任何回测文件。
3. 保留头部 `sdk: docker`、`app_port: 8501`；不要再嵌套一层 web。
   Dockerfile 使用 uid 1000 的非 root 用户 user，HOME 为可写的 /home/user，
   将 app.py、core.py 及配置以 user 所有权复制到 /home/user/app，根目录部署可用 `import core`；
   配置关闭使用统计，以 0.0.0.0:8501 启动 Streamlit。
4. Space 构建时按 requirements.txt 安装依赖并启动；在页面点击“跑演示”，
   确认报告包含 FAIL 和 DSR 0.297，再测试自己的有效结果及 HTML 下载。
5. 公开部署前自行评估托管平台的数据处理与访问设置；账号创建、上传和发布另行操作。

## 已知限制

分析进行中再次点击或切换语言，可能需要重新上传文件。
