"""Streamlit UI; all analysis and safe input errors come from core."""

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx
from oss_backtest_kit.report import DISCLAIMER

try:
    from web import core
except ModuleNotFoundError as exc:
    if exc.name != "web":
        raise
    import core


def release_upload(uploaded):
    if uploaded is not None:
        uploaded.close()
    ctx = get_script_run_ctx()
    ctx.uploaded_file_mgr.remove_session_files(ctx.session_id)
    st.session_state.upload_generation += 1


def main():
    st.set_page_config(page_title="回测过拟合体检", page_icon="🔎")
    st.title("回测过拟合体检 / Backtest checkup")
    st.warning("本体检只能降低把过拟合回测当真的风险，不能证明策略会赚钱\n\n" + DISCLAIMER)
    english = st.selectbox("界面语言 / Language", ["中文", "English"]) == "English"

    def label(zh, en):
        return en if english else zh

    st.write(label("上传已有回测结果，检查多次尝试后有多少表现可能只是运气。",
                   "Upload an existing backtest to check how much could be luck after many trials."))
    st.caption("Check an existing backtest for overfitting; no trading or market data downloads.")
    st.caption(label(
        "上传管理器在内存中保留原件，不写入磁盘；体检结束或会话结束即释放。"
        "本页部署在 Streamlit Community Cloud，上传的文件会经过它的服务器；请勿上传含敏感信息的文件。"
        "分析时会使用临时文件，调用结束即清理。"
        "只支持常见 zip 压缩（deflate，也支持未压缩存储）。",
        "The upload manager keeps originals in memory, without writing to disk; they are released "
        "when the checkup or session ends. "
        "This page runs on Streamlit Community Cloud, so uploaded files pass through its servers; "
        "do not upload sensitive files. "
        "Analysis uses temporary files, removed after the call. "
        "ZIP supports deflate and stored members only."))
    st.session_state.setdefault("upload_generation", 0)
    uploaded = st.file_uploader(
        label("上传回测结果（zip / json / csv）", "Upload backtest results (zip / json / csv)"),
        type=["zip", "json", "csv"],
        key=f"upload_{st.session_state.upload_generation}",
        max_upload_size=core.MAX_UPLOAD_BYTES // (1024 * 1024),
        help=label("上限 20 MiB；freqtrade 请选实际结果文件，而非配置或 meta 文件。",
                   "Limit: 20 MiB. For freqtrade, choose results, not config or meta files."))
    trials_text = st.text_input(
        label("试过多少个版本（含没保存的）", "How many versions did you try (including unsaved ones)?"),
        placeholder=label("留空 = 使用文件里的结果数", "Leave blank to use the result count"),
        help=label("少报会低估过拟合风险；留空时报告最多只能到 CAUTION。",
                   "Undercounting understates risk; leaving this blank caps the verdict at CAUTION."))
    strategy = st.text_input(
        label("策略名（可选，多策略文件才需要）", "Strategy name (optional; for multi-strategy files)"))
    start = st.button(label("开始体检", "Run checkup"))
    demo = st.button(label("跑演示", "Run demo"))
    if start or demo:
        for key in ("report_markdown", "report_html", "report_error"):
            st.session_state.pop(key, None)
        n_trials = None
        if start and trials_text:
            try:
                if not (trials_text.isascii() and trials_text.isdecimal()):
                    raise ValueError
                n_trials = int(trials_text)
                if n_trials < 1:
                    raise ValueError
            except ValueError:
                st.session_state.report_error = label(
                    "试过的版本数请留空或填写 ≥1 的正整数（仅数字）。",
                    "Leave trials blank or enter digits for a positive integer (at least 1).")
                release_upload(uploaded)
                st.rerun()
        if start and uploaded is None:
            st.info(label("请先选择 zip、json 或 csv 文件，或点击“跑演示”。",
                          "Choose a zip, json or csv file first, or click Run demo."))
            return
        try:
            with st.spinner(label("正在生成报告…", "Generating report…")):
                markdown, html = (core.run_demo() if demo else core.run_upload(
                    uploaded.name, uploaded.getvalue(), n_trials=n_trials,
                    strategy=strategy.strip() or None))
                st.session_state.report_markdown = markdown
                st.session_state.report_html = html
        except core.UploadError as exc:
            st.session_state.report_error = str(exc)
        finally:
            release_upload(uploaded)
        st.rerun()
    if "report_error" in st.session_state:
        st.error(st.session_state.report_error)
    if "report_markdown" in st.session_state:
        st.markdown(st.session_state.report_markdown, unsafe_allow_html=False)
        st.download_button(label("下载 HTML 报告", "Download HTML report"),
                           data=st.session_state.report_html, file_name="checkup.html",
                           mime="text/html", on_click="ignore")


if __name__ == "__main__":
    main()
