"""Exercise the real UI, including Streamlit 1.58's upload test support."""

import io
from pathlib import Path
import zipfile

import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1 import local_script_runner
from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager

ROOT = Path(__file__).resolve().parents[2]
REAL = next(p for p in (ROOT / "tests/data/real_freqtrade_2026_10_futures").glob(
    "backtest-result-*.json") if not p.stem.endswith("_config"))


def app():
    at = AppTest.from_file(str(ROOT / "web/app.py"), default_timeout=30).run()
    assert not at.exception
    return at


def click(at, label):
    next(button for button in at.button if button.label == label).click().run()
    assert not at.exception
    return at


def page(at):
    return "\n".join(element.value for element in at.markdown)


@pytest.mark.parametrize("language,notice", [
    ("中文", "本页部署在 Streamlit Community Cloud，上传的文件会经过它的服务器；请勿上传含敏感信息的文件。"),
    ("English", "This page runs on Streamlit Community Cloud, so uploaded files pass through its servers; "
                "do not upload sensitive files."),
], ids=["zh", "en"])
def test_upload_privacy_notice(language, notice):
    at = app()
    at.selectbox[0].set_value(language).run()
    assert any(notice in caption.value for caption in at.caption)


def test_demo_needs_no_upload_and_has_expected_verdict():
    at = app()
    assert at.text_input[0].value == ""
    assert at.file_uploader[0].allowed_type == [".zip", ".json", ".csv"]
    assert at.file_uploader[0].proto.max_upload_size_mb == 20
    assert "不能证明策略会赚钱" in at.warning[0].value
    click(at, "跑演示")
    assert "FAIL" in page(at) and "0.297" in page(at)
    report = next(element for element in at.markdown if "## Results" in element.value)
    assert not report.proto.allow_html
    download = at.get("download_button")[0]
    assert download.label == "下载 HTML 报告"


@pytest.mark.parametrize("extension", ["json", "zip"])
def test_real_freqtrade_upload_shows_report_and_trials(extension):
    at = app()
    payload = REAL.read_bytes()
    if extension == "zip":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(REAL.name, payload)
        payload = buffer.getvalue()
    at.file_uploader[0].set_value((REAL.stem + "." + extension, payload,
                                 "application/json" if extension == "json" else "application/zip"))
    at.text_input[0].set_value("40")
    click(at, "开始体检")
    assert not at.error
    assert "| Check | Value | Verdict | What it means |" in page(at)
    assert "N=40" in page(at) and "## Results" in page(at)


@pytest.mark.parametrize("extension", ["json", "zip", "csv"])
def test_bad_upload_displays_error_without_exception(extension):
    at = app()
    at.file_uploader[0].set_value(("bad." + extension, b"invalid data", "application/octet-stream"))
    click(at, "开始体检")
    assert len(at.error) == 1
    assert "无法读取或分析文件" in at.error[0].value
    assert "Traceback" not in at.error[0].value
    assert "## Results" not in page(at)
    assert not at.get("download_button")


def test_start_without_upload_explains_next_step():
    at = click(app(), "开始体检")
    assert len(at.info) == 1
    assert "请先选择" in at.info[0].value and "跑演示" in at.info[0].value
    assert not at.error


def test_english_interface_can_run_demo():
    at = app()
    at.selectbox[0].set_value("English").run()
    click(at, "Run demo")
    assert "FAIL" in page(at) and "0.297" in page(at)


def test_strategy_name_is_forwarded_and_whitespace_is_optional():
    at = app()
    at.file_uploader[0].set_value((REAL.name, REAL.read_bytes(), "application/json"))
    at.text_input[1].set_value("unknown-strategy")
    click(at, "开始体检")
    assert at.error and "## Results" not in page(at)
    at.file_uploader[0].set_value((REAL.name, REAL.read_bytes(), "application/json"))
    at.text_input[1].set_value("   ")
    click(at, "开始体检")
    assert not at.error and "## Results" in page(at)


@pytest.mark.parametrize("value", ["1.9", "1e3", "0", "-2", "abc", " 40 ", "²"])
def test_invalid_trials_never_reach_analysis(value, monkeypatch):
    from web import core

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid trials reached analysis")

    monkeypatch.setattr(core, "run_upload", forbidden)
    at = app()
    at.file_uploader[0].set_value((REAL.name, REAL.read_bytes(), "application/json"))
    next(w for w in at.text_input if w.label.startswith("试过")).set_value(value)
    click(at, "开始体检")
    assert len(at.error) == 1 and "正整数" in at.error[0].value
    assert "## Results" not in page(at) and not at.get("download_button")


@pytest.mark.parametrize("value,expected", [("", None), ("40", 40)])
def test_valid_trials_are_forwarded_exactly(value, expected, monkeypatch):
    from web import core

    seen = []
    original = core.run_upload

    def record(*args, **kwargs):
        seen.append(kwargs["n_trials"])
        return original(*args, **kwargs)

    monkeypatch.setattr(core, "run_upload", record)
    at = app()
    at.file_uploader[0].set_value((REAL.name, REAL.read_bytes(), "application/json"))
    next(w for w in at.text_input if w.label.startswith("试过")).set_value(value)
    click(at, "开始体检")
    assert not at.error and seen == [expected]
    assert "N=" + str(expected or 1) in page(at)


@pytest.mark.parametrize("outcome", ["success", "error", "demo", "invalid_trials"])
def test_analysis_releases_upload_and_preserves_only_reports(outcome, monkeypatch):
    managers, received = [], []

    class ObservedManager(MemoryUploadedFileManager):
        def add_file(self, session_id, file):
            received.append(file.data)
            super().add_file(session_id, file)

    def observe(endpoint):
        manager = ObservedManager(endpoint)
        managers.append(manager)
        return manager

    monkeypatch.setattr(local_script_runner, "MemoryUploadedFileManager", observe)
    at = app()
    if outcome == "invalid_trials":
        payload = ("date,return\n" + "\n".join(
            f"2024-01-{day:02d},0.01" for day in range(1, 31))).encode()
        at.file_uploader[0].set_value(("synthetic.csv", payload, "text/csv"))
        at.text_input[0].set_value("1.9")
    else:
        payload = b"invalid data" if outcome == "error" else REAL.read_bytes()
        at.file_uploader[0].set_value((REAL.name, payload, "application/json"))
    old_key = at.file_uploader[0].key
    click(at, "跑演示" if outcome == "demo" else "开始体检")
    assert payload in received  # Ensure the manager actually received the upload.
    assert not any(m.file_storage for m in managers[-1:])
    assert at.file_uploader[0].key != old_key
    assert at.file_uploader[0].value is None
    state = at.session_state.filtered_state
    assert old_key not in state
    assert all(not isinstance(v, (bytes, bytearray, io.BytesIO)) for v in state.values())
    if outcome in ("error", "invalid_trials"):
        assert at.error and not at.get("download_button")
        assert state["report_error"] == at.error[0].value
        if outcome == "invalid_trials":
            assert "正整数" in at.error[0].value
            at.run()
            assert not at.exception and "正整数" in at.error[0].value
    else:
        report = page(at)
        assert "## Results" in state["report_markdown"]
        assert state["report_html"].startswith("<!doctype html>")
        at.selectbox[0].set_value("English").run()
        assert "## Results" in page(at) and at.get("download_button")
        assert state["report_markdown"].strip() in report
