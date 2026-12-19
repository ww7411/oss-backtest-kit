"""Release hygiene tests: spec items B4.2, B4.3, B5.2 in docs/SPEC_B.md."""

import re
import io
import os
import runpy
import shlex
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import oss_backtest_kit  # noqa: E402

PUBLIC_TOP = ["README.md", "README.zh-CN.md", "CHANGELOG.md", "LICENSE", "pyproject.toml", "MANIFEST.in", "SCAN_REPORT.md"]
TEXT_SUFFIX = {".py", ".md", ".ipynb", ".yml", ".csv", ".json", ".toml", ".in", ""}


def _public_text_files():
    files = [ROOT / n for n in PUBLIC_TOP if (ROOT / n).exists()]
    for sub in ("src", "tests", "examples", ".github", "docs"):
        for p in sorted((ROOT / sub).rglob("*")):
            if any(part.endswith(".egg-info") for part in p.relative_to(ROOT).parts):
                continue
            if p.is_file() and p.suffix in TEXT_SUFFIX and "__pycache__" not in p.parts:
                files.append(p)
    assert len(files) > 20
    return files


def test_public_text_files_exclude_egg_info(tmp_path, monkeypatch):
    src = tmp_path / "src"
    metadata = src / "example.egg-info" / "PKG-INFO"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes((ROOT / "README.md").read_bytes())
    readme = tmp_path / "README.zh-CN.md"
    readme.write_bytes((ROOT / readme.name).read_bytes())
    # Keep the fixture above the public file count threshold.
    for i in range(20):
        (src / f"module_{i}.py").touch()

    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    files = _public_text_files()
    assert metadata not in files
    assert readme in files


def test_b4_2_readme_sections():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?(?:-->|\Z)", "", text, flags=re.S)
    heads = re.findall(r"^## (.+)$", text, flags=re.M)
    assert heads[0] == "Try it in 30 seconds"                      # first section
    opening = text.split("\n## ", 1)[0]
    opening = re.sub(r"^```[^\n]*\n.*?^```[^\n]*$", "", opening, flags=re.M | re.S)
    preview = re.search(r"^!\[Overfitting checkup report[^\]\n]*\]\(https://raw\.githubusercontent\.com/"
                        r"ww7411/oss-backtest-kit/main/(examples/checkup_preview\.png)\)$",
                        opening, re.M)
    sample = re.search(r"^\[Read the full sample report\]\(https://github\.com/"
                       r"ww7411/oss-backtest-kit/blob/main/(examples/checkup_sample\.md)\)", opening, re.M)
    assert preview and sample, "Opening must show a Markdown image and full report link"
    for match in (preview, sample):
        assert (ROOT / match.group(1)).is_file(), match.group(1)
    install = text.index("python -m pip install oss-backtest-kit==0.4.0")
    demo = text.index("python -m oss_backtest_kit.checkup --demo --html report.html")
    snippet = text.index("from numpy.random import default_rng")
    own = text.index("python -m oss_backtest_kit.checkup my_result.zip --trials 20 --html report.html")
    assert preview.start() < sample.start() < text.index("## Try it in 30 seconds") < install < demo < snippet < own
    assert own < text.index("## Quick start") < text.index("![Equity curve")
    assert "examples/checkup_preview.png" in text[:install]
    quickref = text.split("### Your results: quick reference")[1].split("\n## ")[0]
    for needle in (".last_result.json", "date,return", "date,equity", "0.01 = 1%", "unsaved",
                   "same period", "`n/a`", "`0`", "`2`", "Fewer than 30 daily returns",
                   "parameter, input or report-writing failure", "stderr"):
        assert needle in quickref
    assert "Checkup: is this backtest overfitted?" in heads
    section = text.split("## Checkup: is this backtest overfitted?")[1].split("\n## ")[0]
    for needle in ("python -m oss_backtest_kit.checkup", "--trials", "examples/checkup_demo.py",
                   "cannot show that a strategy will make money", "PASS, CAUTION, FAIL"):
        assert needle in section


def test_b4_2_readme_csv_to_html(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    command = re.search(r"^python -m oss_backtest_kit\.checkup my_result\.zip .+$", readme, re.M)
    assert command, "README must contain the own-result HTML command"
    argv = shlex.split(command.group())
    source = tmp_path / "daily.csv"
    source.write_text("date,return\n" + "".join(
        "%s,%s\n" % (date(2024, 1, 1) + timedelta(days=i), 0.01 if i % 2 else -0.005)
        for i in range(30)), encoding="ascii")
    argv[0], argv[3] = sys.executable, str(source)
    result = subprocess.run(argv, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert html.startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    assert "<h1>Overfitting checkup</h1>" in html and "<table>" in html
    assert "30 returns (2024-01-01 to 2024-01-30)" in html
    assert "Trials counted (N): 20</li>" in html


def test_b4_4_checkup_sample_reproduces_readme():
    scope = runpy.run_path(str(ROOT / "examples" / "checkup_preview.py"))
    report = scope["sample_report"]()
    assert report.overall == "fail"
    for key, shown in (("sharpe", "1.66"), ("psr", "0.950"), ("dsr", "0.297"), ("pbo", "0.79")):
        assert report.metric(key).shown == shown
    sample = (ROOT / "examples" / "checkup_sample.md").read_text(encoding="ascii")
    assert sample == scope["SAMPLE_NOTE"] + report.to_markdown()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    code = re.findall(r"```python\n(.*?)\n```", readme, re.S)[0]
    assert len(code.splitlines()) == 3
    buf = io.StringIO()
    with redirect_stdout(buf):
        exec(compile(code, "<readme>", "exec"), {})
    assert buf.getvalue().rstrip() == report.to_markdown().rstrip()
    assert (ROOT / "examples" / "checkup_preview.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_b4_3_changelog_and_version():
    version = oss_backtest_kit.__version__
    assert version == "0.5.0"   # written out on purpose: whoever changes the version must update this test too
    assert 'version = "%s"' % version in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    log = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.findall(r"^## (\S+)", log, flags=re.M)[:5] == [version, "0.4.0", "0.3.0", "0.2.0", "0.1.0"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # release candidate: README installs the last release (0.4.0) until 0.5.0 is on PyPI
    assert "## Status\n\nVersion %s is a release candidate. Version 0.4.0 is available on PyPI." % version in readme
    assert "0.3.0" not in readme
    assert "examples/quickstart.ipynb): install 0.4.0," in readme
    assert "Available after installing" not in readme
    assert "python -m oss_backtest_kit.checkup --demo --html report.html" in readme
    assert 'description = "Overfitting checkups for existing freqtrade or CSV backtest results."' in (ROOT / "pyproject.toml").read_text(encoding="ascii")


def test_b5_2_package_ascii_and_clean():
    # Only the language link and the translation introduce non-ASCII README text.
    english = (ROOT / "README.md").read_text(encoding="utf-8")
    link, body = english.split("\n", 1)
    assert link == (
        "\u7b80\u4f53\u4e2d\u6587\uff1a[README.zh-CN.md]"
        "(https://github.com/ww7411/oss-backtest-kit/blob/main/README.zh-CN.md)"
    )
    assert body.isascii()
    chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    assert chinese.splitlines()[0] == "English: [README.md](README.md)"

    for p in sorted((ROOT / "src").rglob("*.py")):
        p.read_text(encoding="ascii")
    cjk = re.compile("[\u2e80-\u9fff\u3000-\u303f\uff00-\uffef]")
    for p in _public_text_files():
        if "audit_ce" in p.parts or p in (ROOT / "README.md", ROOT / "README.zh-CN.md"):
            continue
        assert not cjk.search(p.read_text(encoding="utf-8")), p
    # no local home-directory paths in any public text file
    for p in _public_text_files():
        text = p.read_text(encoding="utf-8")
        for prefix in ("/Us" + "ers/", "/ho" + "me/", "C:\\\\Us" + "ers"):
            assert prefix not in text, (p, prefix)


def test_spec_names_for_b4_b5_exist_in_tests():
    spec = (ROOT / "docs" / "SPEC_B.md").read_text(encoding="utf-8")
    named = set(re.findall(r"`(test_b[45]_\w+)`", spec))
    defined = set()
    for p in (ROOT / "tests").glob("test_*.py"):
        defined |= set(re.findall(r"^def (test_b[45]_\w+)", p.read_text(encoding="utf-8"), re.M))
    assert named and named == defined
