"""Offline, request-scoped adapter for the backtest checkup (no UI dependency)."""

from copy import copy
import io
from numbers import Integral
import os
from pathlib import Path
import sys
import tempfile
import zipfile

from oss_backtest_kit._demo import demo_report
from oss_backtest_kit.checkup import checkup
from oss_backtest_kit.loaders import load_csv, load_freqtrade
from oss_backtest_kit.loaders.freqtrade_results import MAX_JSON_BYTES

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_ZIP_CHUNK_BYTES = 64 * 1024
_GENERIC_ERROR = ("无法读取或分析文件，请检查格式、日期和数值后重试。 "
                  "Cannot check this file; verify its format, dates and values.")


class UploadError(ValueError):
    """Safe bilingual message for the caller to display without a traceback."""


def _input_error(exc):
    # Classify known failures, but never echo paths, names or input contents.
    try:
        message = str(exc)
    except Exception:
        message = ""
    if "); pass strategy= (command line: --strategy NAME)" in message:
        return UploadError("文件含多个策略，请指定一个策略。 "
                           "The file contains multiple strategies; specify one strategy.")
    if "no starting_balance or dry_run_wallet in the file" in message:
        return UploadError("文件缺少起始余额，请上传包含起始余额的结果。 "
                           "The result must include its starting balance.")
    if "observations is too few; at least " in message:
        return UploadError("数据不足，请提供至少 30 个日收益（净值需至少 31 天）。 "
                           "Provide at least 30 daily returns or 31 daily equity points.")
    return UploadError(_GENERIC_ERROR)


def _write_zip_result(data, basename, path):
    """Apply the package's member-selection rules without extracting paths."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        member = os.path.splitext(basename)[0] + ".json"
        if member not in names:
            candidates = sorted({n for n in names if n.endswith(".json")
                                 and not n.endswith(".meta.json") and "/" not in n})
            if len(candidates) != 1:
                raise ValueError("ambiguous results member")
            member = candidates[0]
        if names.count(member) != 1:
            raise ValueError("duplicate results member")
        info = archive.getinfo(member)
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            return UploadError("ZIP 结果成员仅支持存储或 DEFLATE 压缩。 "
                               "The ZIP results member must use STORED or DEFLATED compression.")
        if info.file_size > MAX_JSON_BYTES:
            raise ValueError("results member too large")
        # ZipExtFile clips output at file_size. Read to the codec's EOF or
        # our own budget, keeping the original size for the consistency check.
        read_info = copy(info)
        read_info.file_size = sys.maxsize
        written = 0
        with archive.open(read_info) as source, path.open("wb") as output:
            while chunk := source.read(_ZIP_CHUNK_BYTES):
                if written + len(chunk) > MAX_JSON_BYTES:
                    raise ValueError("results member too large")
                output.write(chunk)
                written += len(chunk)
        if written != info.file_size:
            raise ValueError("results member size mismatch")


def _run_upload(name, data, n_trials, strategy):
    """Return the package's (Markdown, HTML) or a local validation error.

    Only the extension controls disk paths. The basename supplies report labels
    and ZIP member selection, never a destination filename. No balance, dates,
    or observations are invented to make an incomplete input pass.
    """
    if n_trials is not None and (isinstance(n_trials, bool)
                                or not isinstance(n_trials, Integral) or n_trials < 1):
        return UploadError("试过的版本数须留空或填写正整数。 "
                           "The trial count must be omitted or a positive integer.")
    if not isinstance(name, str):
        return UploadError("请提供带扩展名的文件名。 Please provide a filename with an extension.")
    basename = os.path.basename(name.replace("\\", "/"))
    stem, extension = os.path.splitext(basename)
    extension = extension.lower()
    if extension not in (".zip", ".json", ".csv"):
        return UploadError("仅支持 .zip、.json 或 .csv 文件。 Only .zip, .json or .csv files are supported.")
    if not isinstance(data, (bytes, bytearray)):
        return UploadError("请上传文件字节内容。 Please upload the file as bytes.")
    if not data:
        return UploadError("文件为空，请重新选择文件。 The file is empty; choose another file.")
    if len(data) > MAX_UPLOAD_BYTES:
        return UploadError("文件超过 20 MiB，请缩小后重试。 The file exceeds the 20 MiB upload limit.")
    if extension == ".csv" and strategy is not None:
        return UploadError("CSV 文件不支持指定策略。 CSV files do not accept a strategy option.")
    with tempfile.TemporaryDirectory(prefix="oss-checkup-") as directory:
        path = Path(directory) / ("upload.csv" if extension == ".csv" else "upload.json")
        if extension == ".zip":
            error = _write_zip_result(data, basename, path)
            if error is not None:
                return error
        else:
            path.write_bytes(data)
        source = (load_csv(path) if extension == ".csv"
                  else load_freqtrade(path, strategy=strategy))
        source.name = stem + source.name[len("upload"):]
        report = checkup(source, n_trials=n_trials)
        return report.to_markdown(), report.to_html()


def run_upload(name, data, n_trials=None, strategy=None):
    """Return CLI-equivalent reports, selecting one strategy as CLI --strategy does."""
    try:
        result = _run_upload(name, data, n_trials, strategy)
        if not isinstance(result, UploadError):
            return result
        error = result
    except Exception as exc:
        try:
            error = _input_error(exc)
        except Exception:
            error = UploadError(_GENERIC_ERROR)
    # Raise outside every handler: from None alone still retains __context__.
    raise error from None


def run_demo():
    """Return exactly the built-in CLI --demo report, including its notices."""
    try:
        report = demo_report()
        return report.to_markdown(), report.to_html()
    except Exception:
        error = UploadError("演示暂时无法生成，请重试。 Cannot generate the demo; please retry.")
    raise error from None
