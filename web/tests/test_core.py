"""Offline parity, input validation and request-lifetime privacy tests."""

from datetime import date, timedelta
from hashlib import sha256
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile
import zlib

import pytest

from oss_backtest_kit.checkup import CheckupError, Report, checkup
from oss_backtest_kit.loaders import LoaderError
from oss_backtest_kit.report import DEMO_NOTE, DISCLAIMER

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests" / "data"
REAL = next(p for p in (DATA / "real_freqtrade_2026_10_futures").glob("backtest-result-*.json")
            if not p.stem.endswith("_config"))
# Explicit loading keeps web outside the installed main package and needs no __init__.py.
SPEC = importlib.util.spec_from_file_location("web_core", ROOT / "web" / "core.py")
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)

@pytest.fixture(autouse=True)
def no_temp_leaks(tmp_path, monkeypatch):
    directory = tmp_path / "request-temp"
    directory.mkdir()
    monkeypatch.setenv("TMPDIR", str(directory))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert Path(tempfile.gettempdir()) == directory
    # Include siblings of tmp_path. CLI fixtures may change between requests.
    def snapshot():
        files = {}
        for p in tmp_path.parent.rglob("*"):
            if p.is_symlink():
                files[p] = ("link", os.readlink(p))
            elif p.is_file():
                digest = sha256()
                with p.open("rb") as source:
                    for chunk in iter(lambda: source.read(65536), b""):
                        digest.update(chunk)
                files[p] = digest.digest()
            else:
                files[p] = None
        return files
    def guarded(function):
        def call(*args, **kwargs):
            previous = snapshot()
            try:
                return function(*args, **kwargs)
            finally:
                assert list(directory.iterdir()) == [], "request left files in TMPDIR"
                assert snapshot() == previous, "request wrote outside its temporary directory"
        return call
    for name in ("run_upload", "run_demo"):
        monkeypatch.setattr(core, name, guarded(getattr(core, name)))
    yield
    assert list(directory.iterdir()) == []

def assert_report(pair):
    markdown, html = pair
    assert markdown.startswith("# Overfitting checkup\n\n> **Read this first.** " + DISCLAIMER)
    assert html.startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    assert DISCLAIMER in html and "## Results" in markdown

def assert_safe(error):
    message = str(error)
    assert re.search(r"[\u4e00-\u9fff]", message) and re.search(r"[A-Za-z]{3,}", message)
    assert "Traceback" not in message
    assert str(ROOT) not in message and tempfile.gettempdir() not in message
    assert error.__suppress_context__ is True
    assert error.__context__ is None
    assert error.__cause__ is None

def equity_bytes():
    # Same equity format as equity.csv, but enough observations for checkup.
    lines = ["timestamp,equity"]
    equity = 100.0
    for i in range(61):
        lines.append("%s,%.10f" % (date(2024, 1, 1) + timedelta(days=i), equity))
        equity *= 1 + (0.008, -0.005, 0.003, -0.002, 0.001)[i % 5]
    return ("\n".join(lines) + "\n").encode()

def test_demo_matches_cli_byte_for_byte(tmp_path):
    pair = core.run_demo()
    assert_report(pair)
    for text in pair:
        assert "FAIL" in text and "0.297" in text and DEMO_NOTE in text
    output = tmp_path / "demo.html"
    result = subprocess.run(
        [sys.executable, "-m", "oss_backtest_kit.checkup", "--demo", "--html", str(output)], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), capture_output=True,
        text=True, timeout=120)
    assert result.returncode == 0 and not result.stderr
    assert pair[0] == result.stdout
    assert pair[1] == output.read_text(encoding="utf-8")
    assert re.search(r'Overall: <span class="v fail">FAIL</span>', pair[1])

def test_upload_real_json_matches_package():
    expected = checkup(REAL, n_trials=40)
    pair = core.run_upload(REAL.name, REAL.read_bytes(), n_trials=40)
    assert_report(pair)
    assert pair == (expected.to_markdown(), expected.to_html())

def test_original_short_fixtures_keep_package_refusals():
    old = DATA / "freqtrade_2021_1_no_balance.json"
    with pytest.raises(LoaderError, match="starting_balance"):
        checkup(old, n_trials=40)
    with pytest.raises(CheckupError, match="8 observations is too few"):
        checkup(old, n_trials=40, load_options={"starting_balance": 500})
    with pytest.raises(core.UploadError, match="起始余额") as error:
        core.run_upload(old.name, old.read_bytes(), n_trials=40)
    assert_safe(error.value)
    csv = DATA / "equity.csv"
    with pytest.raises(CheckupError, match="3 observations is too few"):
        checkup(csv)
    with pytest.raises(core.UploadError, match="30") as error:
        core.run_upload(csv.name, csv.read_bytes())
    assert_safe(error.value)

def test_csv_report_matches_package(tmp_path):
    path = tmp_path / "equity.csv"
    path.write_bytes(equity_bytes())
    pair = core.run_upload(path.name, path.read_bytes())
    assert_report(pair)
    expected = checkup(path)
    assert pair == (expected.to_markdown(), expected.to_html())

def test_trials_change_dsr():
    data = REAL.read_bytes()
    default = core.run_upload(REAL.name, data)[0]
    forty = core.run_upload(REAL.name, data, n_trials=40)[0]
    dsr = lambda md: next(line for line in md.splitlines() if line.startswith("| DSR ("))
    assert default != forty and dsr(default) != dsr(forty)
    assert "N=40" in dsr(forty) and "N=1" in dsr(default)

@pytest.mark.parametrize("name,data,trials", [
    ("bad.json", b"not json", None), ("bad.zip", b"not zip", None),
    ("bad.csv", b"\xff\x00", None), ("empty.json", b"", None),
    ("file.txt", b"abc", None), ("huge.csv", b"x" * (20 * 1024 * 1024 + 1), None),
    ("file.csv", b"abc", 0), ("file.csv", b"abc", -3), ("file.csv", b"abc", "x"),
    ("file.csv", b"abc", True), ("file.csv", b"abc", 1.5),
    ("bad.json", b"{", None), ("bad.json", b"[]", None),
    ("file.csv", None, None), (None, b"abc", None),
])
def test_invalid_uploads_are_safe(name, data, trials):
    with pytest.raises(core.UploadError) as error:
        core.run_upload(name, data, trials)
    assert_safe(error.value)

def make_zip(members, compression=zipfile.ZIP_DEFLATED):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, value in (members.items() if isinstance(members, dict) else members):
            archive.writestr(name, value)
    return buffer.getvalue()

def test_real_zip_selects_original_member_without_extracting():
    data = make_zip({REAL.name: REAL.read_bytes(), REAL.stem + "_config.json": b"{}",
                     REAL.stem + "_params.json": b"{}", "../do-not-create": b"private"})
    expected = checkup(REAL, n_trials=40)
    assert core.run_upload(REAL.stem + ".zip", data, 40) == (
        expected.to_markdown(), expected.to_html())

def multistrategy_bytes():
    doc = json.loads(REAL.read_bytes())
    second = json.loads(json.dumps(next(iter(doc["strategy"].values()))))
    second["trades"] = second["trades"][:6]
    second["profit_total_abs"] = sum(t["profit_abs"] for t in second["trades"])
    doc["strategy"]["Other"] = second
    for i in range(4):
        doc["strategy"]["Variant%d" % i] = second
    return json.dumps(doc).encode()

def cli_file(path, output, trials=None, strategy=None):
    arguments = [sys.executable, "-m", "oss_backtest_kit.checkup", str(path), "--html", str(output)]
    if trials is not None:
        arguments += ["--trials", str(trials)]
    if strategy is not None:
        arguments += ["--strategy", strategy]
    return subprocess.run(arguments, cwd=ROOT, env=dict(os.environ, PYTHONPATH="src"),
                          capture_output=True, text=True, timeout=120)

@pytest.mark.parametrize("extension", ["json", "zip"])
@pytest.mark.parametrize("trials", [None, 40])
def test_multistrategy_requires_selection_like_cli(tmp_path, extension, trials):
    payload = multistrategy_bytes()
    path = tmp_path / ("multi." + extension)
    path.write_bytes(make_zip({"multi.json": payload}) if extension == "zip" else payload)
    result = cli_file(path, tmp_path / "refused.html", trials)
    assert result.returncode == 2 and "--strategy" in result.stderr
    assert not result.stdout
    with pytest.raises(core.UploadError, match="文件含多个策略，请指定一个策略") as error:
        core.run_upload(path.name, path.read_bytes(), trials)
    assert_safe(error.value)
    assert "Other" not in str(error.value) and "Variant" not in str(error.value)

@pytest.mark.parametrize("extension", ["json", "zip"])
@pytest.mark.parametrize("trials", [None, 40])
def test_selected_strategy_matches_cli_file_entry(tmp_path, extension, trials):
    payload = multistrategy_bytes()
    path = tmp_path / ("multi." + extension)
    path.write_bytes(make_zip({"multi.json": payload}) if extension == "zip" else payload)
    output = tmp_path / "selected.html"
    result = cli_file(path, output, trials, "Other")
    assert result.returncode == 0 and not result.stderr
    pair = core.run_upload(path.name, path.read_bytes(), trials, strategy="Other")
    assert_report(pair)
    assert pair == (result.stdout, output.read_text(encoding="utf-8"))
    assert "multi:Other" in pair[0] and "Variant" not in pair[0]
    if trials is None:
        assert "The number of trials was not given, so N = 1" in pair[0]
        assert "N=1" in pair[0]

@pytest.mark.parametrize("extension", ["json", "zip"])
def test_unknown_strategy_is_safe(tmp_path, extension):
    payload = multistrategy_bytes()
    path = tmp_path / ("multi." + extension)
    path.write_bytes(make_zip({"multi.json": payload}) if extension == "zip" else payload)
    result = cli_file(path, tmp_path / "unknown.html", strategy="SECRET_STRATEGY")
    assert result.returncode == 2
    with pytest.raises(core.UploadError) as error:
        core.run_upload(path.name, path.read_bytes(), strategy="SECRET_STRATEGY")
    assert_safe(error.value)
    assert "SECRET_STRATEGY" not in str(error.value) and "Other" not in str(error.value)

@pytest.mark.parametrize("name", ["../../sensitive.csv", r"C:\private\sensitive.CSV",
                                  "../../sensitive.json", r"C:\private\sensitive.JSON",
                                  "../../sensitive.zip", r"C:\private\sensitive.ZIP"])
def test_upload_names_never_become_disk_paths(name, monkeypatch):
    csv = name.lower().endswith(".csv")
    real_loader = core.load_csv if csv else core.load_freqtrade
    def inspect_path(path, **kwargs):
        assert path.name == ("upload.csv" if csv else "upload.json")
        assert path.parent.parent == Path(tempfile.gettempdir())
        assert path.is_file()
        return real_loader(path, **kwargs)
    monkeypatch.setattr(core, "load_csv" if csv else "load_freqtrade", inspect_path)
    payload = equity_bytes() if csv else REAL.read_bytes()
    if name.lower().endswith(".zip"):
        payload = make_zip({"sensitive.json": payload, "../probe": b"SECRET_COPY"})
    pair = core.run_upload(name, payload)
    assert_report(pair)
    assert "sensitive" in pair[0] and "private" not in pair[0]

@pytest.mark.parametrize("stage", ["load", "checkup", "markdown", "html"])
def test_failures_clean_up_and_hide_internal_details(stage, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError(str(ROOT / "private-file") + " internal detail")
    target, attribute = {"load": (core, "load_csv"), "checkup": (core, "checkup"),
                         "markdown": (Report, "to_markdown"), "html": (Report, "to_html")}[stage]
    monkeypatch.setattr(target, attribute, fail)
    with pytest.raises(core.UploadError) as error:
        core.run_upload("equity.csv", equity_bytes())
    assert_safe(error.value)
    assert "internal detail" not in str(error.value)

@pytest.mark.parametrize("exception", [core.UploadError, LoaderError, ValueError])
@pytest.mark.parametrize("suffix", ["", " observations is too few; at least 30 are needed"])
def test_loader_error_text_stays_private(exception, suffix, monkeypatch):
    marker = "SYNTHETIC_PRIVATE_MARKER"
    def fail(path):
        raise exception(f"{path} {marker}{suffix}")
    monkeypatch.setattr(core, "load_csv", fail)
    with pytest.raises(core.UploadError) as error:
        core.run_upload("equity.csv", equity_bytes())
    assert_safe(error.value)
    message = str(error.value)
    assert marker not in message and "upload.csv" not in message
    if suffix:
        assert "Provide at least 30" in message
    else:
        assert message == core._GENERIC_ERROR

def test_demo_errors_use_same_public_exception(monkeypatch):
    def fail():
        raise CheckupError("internal path " + str(ROOT))
    monkeypatch.setattr(core, "demo_report", fail)
    with pytest.raises(core.UploadError) as error:
        core.run_demo()
    assert_safe(error.value)

@pytest.mark.parametrize("extension", ["csv", "zip"])
def test_upload_limit_rejects_otherwise_valid_input(extension, monkeypatch):
    assert core.MAX_UPLOAD_BYTES == 20 * 1024 * 1024
    payload = equity_bytes() if extension == "csv" else make_zip({"sample.json": REAL.read_bytes()})
    monkeypatch.setattr(core, "MAX_UPLOAD_BYTES", len(payload))
    assert_report(core.run_upload("sample." + extension, payload))
    monkeypatch.setattr(core, "MAX_UPLOAD_BYTES", len(payload) - 1)
    with pytest.raises(core.UploadError, match="20 MiB") as error:
        core.run_upload("sample." + extension, payload)
    assert_safe(error.value)

def test_zip_declared_size_refused_before_open(monkeypatch):
    payload = make_zip({"sample.json": REAL.read_bytes()})
    monkeypatch.setattr(core, "MAX_JSON_BYTES", len(REAL.read_bytes()) - 1)
    opened = []
    def forbidden(*args, **kwargs):
        opened.append(True)
        raise AssertionError("oversized member was opened")
    monkeypatch.setattr(zipfile.ZipFile, "open", forbidden)
    with pytest.raises(core.UploadError) as error:
        core.run_upload("sample.zip", payload)
    assert_safe(error.value)
    assert opened == []

@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_allowed_zip_reads_multiple_chunks_at_exact_limit(compression, monkeypatch):
    raw = REAL.read_bytes() + b" " * (2 * 65536)
    payload = make_zip({"sample.json": raw}, compression)
    reads = []
    original = zipfile.ZipExtFile.read

    def record_read(source, size=-1):
        reads.append(size)
        return original(source, size)

    monkeypatch.setattr(core, "MAX_JSON_BYTES", len(raw))
    monkeypatch.setattr(zipfile.ZipExtFile, "read", record_read)
    assert_report(core.run_upload("sample.zip", payload))
    assert reads == [65536] * 4  # three chunks and EOF

@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_zip_sidecar_compression_matches_cli(tmp_path, compression):
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sample.json", REAL.read_bytes())
        archive.writestr("notes.txt", b"notes", compress_type=compression)
    output = tmp_path / "sample.html"
    result = cli_file(path, output, trials=40)
    assert result.returncode == 0, result.stderr
    pair = core.run_upload(path.name, path.read_bytes(), n_trials=40)
    assert pair == (result.stdout, output.read_text(encoding="utf-8"))

@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_zip_result_compression_refused_before_open(compression, monkeypatch):
    payload = make_zip({"sample.json": REAL.read_bytes()}, compression)
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported member reached the decoder")
    monkeypatch.setattr(zipfile.ZipFile, "open", forbidden)
    with pytest.raises(core.UploadError, match="STORED or DEFLATED") as error:
        core.run_upload("sample.zip", payload)
    assert_safe(error.value)

def test_understated_size_does_not_clip_real_deflate_output(tmp_path, monkeypatch):
    # Inject the smaller declaration at the metadata boundary of an ordinary ZIP.
    # Measure the output of the real zlib decoder as well as what reaches disk.
    block = 65536
    raw = os.urandom(4 * block)
    payload = make_zip({"sample.json": raw})
    getinfo = zipfile.ZipFile.getinfo
    def understated(archive, name):
        info = getinfo(archive, name)
        info.file_size = 1
        return info

    decoded = []
    decompressobj = zlib.decompressobj
    class Decoder:
        def __init__(self, *args):
            self.inner = decompressobj(*args)
        def __getattr__(self, name):
            return getattr(self.inner, name)
        def decompress(self, compressed, max_length=0):
            result = self.inner.decompress(compressed, max_length)
            decoded.append((max_length, len(result)))
            return result

    monkeypatch.setattr(zipfile.ZipFile, "getinfo", understated)
    monkeypatch.setattr(zlib, "decompressobj", Decoder)
    monkeypatch.setattr(core, "MAX_JSON_BYTES", 2 * block + 100)
    path = tmp_path / "result.json"
    with pytest.raises(ValueError, match="results member too large"):
        core._write_zip_result(payload, "sample.zip", path)
    assert path.read_bytes() == raw[:2 * block]
    assert len(decoded) >= 3
    assert all(0 < budget <= block and size <= budget for budget, size in decoded)
    with pytest.raises(core.UploadError) as error:
        core.run_upload("sample.zip", payload)
    assert_safe(error.value)

def test_zip_stops_at_first_chunk_over_128_mib(tmp_path, monkeypatch):
    block = b"x" * 65536
    limit = 128 * 1024 * 1024
    assert core.MAX_JSON_BYTES == limit
    payload = make_zip({"sample.json": b"x"})
    sizes = []
    def read(source, size=-1):
        sizes.append(size)
        assert size == len(block)
        if len(sizes) <= limit // len(block):
            return block
        if len(sizes) == limit // len(block) + 1:
            return b"x"
        pytest.fail("continued reading after the first over-budget byte")

    # Count writes without materializing a large archive or temporary file.
    class Sink(io.RawIOBase):
        written = 0
        def write(self, chunk):
            assert len(chunk) <= len(block)
            self.written += len(chunk)
            return len(chunk)

    sink = Sink()
    monkeypatch.setattr(zipfile.ZipExtFile, "read", read)
    monkeypatch.setattr(Path, "open", lambda path, mode: sink)
    with pytest.raises(ValueError, match="results member too large"):
        core._write_zip_result(payload, "sample.zip", tmp_path / "result.json")
    assert len(sizes) == 2049 and sink.written == limit

def test_zip_ambiguous_members_are_rejected():
    payload = make_zip({"first.json": REAL.read_bytes(), "second.json": REAL.read_bytes()})
    with pytest.raises(core.UploadError) as error:
        core.run_upload("sample.zip", payload)
    assert_safe(error.value)

def test_zip_duplicate_members_are_rejected():
    with pytest.warns(UserWarning, match="Duplicate name"):
        payload = make_zip([("sample.json", REAL.read_bytes()), ("sample.json", REAL.read_bytes())])
    with pytest.raises(core.UploadError) as error:
        core.run_upload("sample.zip", payload)
    assert_safe(error.value)

def test_csv_exception_chain_contains_no_input_or_loader_traceback():
    payload = b"timestamp,returns\n2024-01-01,SYNTHETIC_PRIVATE_MARKER\n"
    with pytest.raises(core.UploadError) as error:
        core.run_upload("secret.csv", payload)
    assert_safe(error.value)
    assert "SYNTHETIC_PRIVATE_MARKER" not in str(error.value)

def test_unprintable_exception_is_safely_classified(monkeypatch):
    class Unprintable(Exception):
        def __str__(self):
            raise RuntimeError("SYNTHETIC_PRIVATE_MARKER")
    assert str(core._input_error(Unprintable())) == core._GENERIC_ERROR

    def fail(*args, **kwargs):
        raise Unprintable()

    monkeypatch.setattr(core, "load_csv", fail)
    with pytest.raises(core.UploadError) as error:
        core.run_upload("sample.csv", equity_bytes())
    assert_safe(error.value)
    assert str(error.value) == core._GENERIC_ERROR

def test_outer_boundary_survives_classifier_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("SYNTHETIC_PRIVATE_MARKER")

    monkeypatch.setattr(core, "_input_error", fail)
    with pytest.raises(core.UploadError) as error:
        core.run_upload("bad.json", b"{")
    assert_safe(error.value)
    assert str(error.value) == core._GENERIC_ERROR
