"""Offline command-line demo and compatibility with the published sample."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from oss_backtest_kit.checkup import main  # noqa: E402
from oss_backtest_kit.report import DEMO_NOTE, DISCLAIMER  # noqa: E402


def test_demo_module_from_empty_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "oss_backtest_kit.checkup", "--demo", "--html", "report.html",
         "--report", "report.md"], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    md = (tmp_path / "report.md").read_text(encoding="ascii")
    page = (tmp_path / "report.html").read_text(encoding="ascii")
    assert result.stdout == md
    assert md.split("\n\n")[:4] == [
        "# Overfitting checkup", "> **Read this first.** " + DISCLAIMER,
        "> **Synthetic demo.** " + DEMO_NOTE, "## Summary",
    ]
    assert page.split("<body>\n", 1)[1].splitlines()[:4] == [
        "<h1>Overfitting checkup</h1>",
        "<blockquote><strong>Read this first.</strong> %s</blockquote>" % DISCLAIMER,
        "<blockquote><strong>Synthetic demo.</strong> %s</blockquote>" % DEMO_NOTE,
        "<h2>Summary</h2>",
    ]
    for text in (md, page):
        assert "Synthetic demo" in text and "Not a trading result" in text
        assert all(value in text for value in ("FAIL", "0.950", "0.297", "0.79"))
    sample = (ROOT / "examples/checkup_sample.md").read_text(encoding="ascii")
    assert md[md.index("## Summary"):] == sample[sample.index("## Summary"):]
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")


def test_demo_module_is_in_package_discovery():
    config = (ROOT / "pyproject.toml").read_text(encoding="ascii")
    _, _, discovery = config.partition("\n[tool.setuptools.packages.find]\n")
    assert discovery.split("\n[", 1)[0].strip() == 'where = ["src"]'
    package = ROOT / "src" / "oss_backtest_kit"
    assert (package / "__init__.py").is_file()
    assert (package / "_demo.py").is_file()


@pytest.mark.parametrize("extra, conflicts", [
    (["missing.csv"], ["source file or directory"]),
    (["--trials", "40"], ["--trials"]),
    (["missing.csv", "--trials", "40", "--kind", "returns", "--fill-flat"],
     ["source file or directory", "--trials", "--kind", "--fill-flat"]),
    (["missing.csv", "--trials", "bad", "--kind", "returns"],
     ["source file or directory", "--trials", "--kind"]),
    (["--starting-balance", "bad", "--kind", "bad", "--seed", "bad"],
     ["--kind", "--starting-balance"]),
    (["--strategy", "X", "--starting-balance", "100", "--time-col", "d", "--value-col", "r",
      "--select", "result_1"],
     ["--time-col", "--value-col", "--strategy", "--starting-balance", "--select"]),
])
def test_demo_conflicts_reported_together(tmp_path, capsys, extra, conflicts):
    output = tmp_path / "report.html"
    output.write_text("keep existing report", encoding="ascii")
    with pytest.raises(SystemExit) as exc:
        main(["--demo", "--html", str(output)] + extra)
    captured = capsys.readouterr()
    assert exc.value.code == 2 and captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "python -m oss_backtest_kit.checkup: error: --demo cannot be combined with: " + ", ".join(conflicts))
    assert output.read_text(encoding="ascii") == "keep existing report"


@pytest.mark.parametrize("existing", ["report", "html", "same", "symlink", "hardlink"])
def test_demo_refuses_existing_outputs(tmp_path, capsys, existing):
    report, page = tmp_path / "report.md", tmp_path / "report.html"
    original = b"keep existing report\r\n\xff\x00"
    output = page if existing == "html" else report
    output.write_bytes(original)
    if existing == "same":
        page = report
    elif existing == "symlink":
        page.symlink_to(report)
    elif existing == "hardlink":
        os.link(report, page)
    assert main(["--demo", "--report", str(report), "--html", str(page)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "File exists" in captured.err and str(output) in captured.err
    assert output.read_bytes() == original
    other = page if output == report else report
    if existing in ("report", "html"):
        assert not other.exists()
    else:
        assert other.read_bytes() == original


@pytest.mark.parametrize("alias", ["same", "resolved"])
def test_demo_refuses_shared_new_output(tmp_path, capsys, alias):
    report = tmp_path / "report"
    page = report
    if alias == "resolved":
        link = tmp_path / "alias"
        link.symlink_to(tmp_path, target_is_directory=True)
        page = link / report.name
    assert main(["--demo", "--report", str(report), "--html", str(page)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "same output file" in captured.err
    assert not report.exists() and not page.exists()


@pytest.mark.parametrize("flag", ["--report", "--html"])
def test_demo_creates_outputs_exclusively(tmp_path, capsys, monkeypatch, flag):
    import builtins

    report, page = tmp_path / "report.md", tmp_path / "report.html"
    target = report if flag == "--report" else page
    original = b"output created after the check\r\n\xff\x00"
    real_open = builtins.open

    def competing_open(path, *args, **kwargs):
        if path == str(target):
            target.write_bytes(original)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", competing_open)
    assert main(["--demo", "--report", str(report), "--html", str(page)]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "File exists" in captured.err and str(target) in captured.err
    assert target.read_bytes() == original
    assert not (page if target == report else report).exists()


def test_file_mode_rejects_invalid_seed_before_help(capsys):
    source = ROOT / "tests" / "data" / "returns.csv"
    assert source.is_file()
    with pytest.raises(SystemExit) as exc:
        main([str(source), "--seed", "bad", "--help"])
    captured = capsys.readouterr()
    assert exc.value.code == 2 and captured.out == ""
    assert captured.err.splitlines()[-1] == (
        "python -m oss_backtest_kit.checkup: error: argument --seed: 'bad' is not a whole number")


@pytest.mark.parametrize("seed", ["bad", "-1"])
def test_demo_validates_applicable_values(seed, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--demo", "--seed", seed])
    assert exc.value.code == 2
    assert "--seed" in capsys.readouterr().err.split("error:")[-1]


def test_demo_needs_no_plotting_or_network(tmp_path, capsys, monkeypatch):
    import builtins
    import socket

    real_import = builtins.__import__

    def no_plotting(name, *args, **kwargs):
        assert name.split(".")[0] != "matplotlib"
        return real_import(name, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise AssertionError("demo must stay offline")

    monkeypatch.setattr(builtins, "__import__", no_plotting)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    assert main(["--demo", "--html", str(tmp_path / "report.html"), "--seed", "3"]) == 0
    captured = capsys.readouterr()
    assert captured.err == "" and "seed 3" in captured.out and "0.297" in captured.out


def test_030_demo_entry():
    log = (ROOT / "CHANGELOG.md").read_text(encoding="ascii")
    entry = log.split("## 0.3.0", 1)[1].split("## 0.2.0", 1)[0]
    assert "--demo --html report.html" in entry and "synthetic" in entry
