"""Smoke tests for the examples. Plot and notebook checks skip when their libraries are missing."""

import io
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import equity_psr_dsr  # noqa: E402
import checkup_demo  # noqa: E402
import ma_crossover  # noqa: E402


def test_ma_crossover_example_runs_and_prints_both_cost_levels():
    buf = io.StringIO()
    with redirect_stdout(buf):
        ma_crossover.main()
    out = buf.getvalue()
    assert "base" in out and "stressed" in out and "DSR=" in out


def test_effect_chart_numbers_are_deterministic_and_deflated():
    a, b = equity_psr_dsr.compute(), equity_psr_dsr.compute()
    assert a["variant"] == b["variant"] and a["psr"] == b["psr"] and a["dsr"] == b["dsr"]
    assert a["n_trials"] == 9 and len(a["equity"]) == 1000
    assert 0.0 < a["dsr"] < a["psr"] < 1.0       # deflating by 9 trials must lower the score
    assert a["variant"] in equity_psr_dsr.GRID
    assert a["psr"] == pytest.approx(0.526, abs=2e-3)   # hand-copied from the shipped picture
    assert a["dsr"] == pytest.approx(0.073, abs=2e-3)


def test_effect_chart_other_seed_gives_other_numbers():
    assert equity_psr_dsr.compute(seed=1)["psr"] != equity_psr_dsr.compute(seed=0)["psr"]


def _png_size(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, i = [], 8
    while i < len(data):
        n, = struct.unpack(">I", data[i:i + 4])
        chunks.append(data[i + 4:i + 8].decode())
        if chunks[-1] == "IHDR":
            size = struct.unpack(">II", data[i + 8:i + 16])
        i += 12 + n
    return size, chunks


def test_pictures_are_written_with_expected_size_and_no_text_metadata():
    pytest.importorskip("matplotlib")
    with tempfile.TemporaryDirectory() as tmp:
        chart, card = os.path.join(tmp, "c.png"), os.path.join(tmp, "s.png")
        equity_psr_dsr.main(["--out", chart, "--social", card])
        assert _png_size(chart)[0] == (900, 500)
        size, chunks = _png_size(card)
        assert size == (1280, 640)
        assert not {"tEXt", "iTXt", "zTXt", "eXIf"} & set(chunks)


def _notebook():
    return json.loads((ROOT / "examples" / "quickstart.ipynb").read_text(encoding="utf-8"))


def test_notebook_is_valid_and_clean():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(str(ROOT / "examples" / "quickstart.ipynb"), as_version=4)
    nbformat.validate(nb)
    text = json.dumps(_notebook())
    for home_dir in ("/Us" + "ers/", "/ho" + "me/", "\\\\Us" + "ers\\\\"):
        assert home_dir not in text
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code")
    assert all(c.execution_count is None for c in nb.cells if c.cell_type == "code")


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the example must not touch the network")
    monkeypatch.setattr("socket.socket.connect", refuse)
    monkeypatch.setattr("socket.socket.connect_ex", refuse)


def test_notebook_first_calculation_displays_checkup(capsys, no_network):
    cells = _notebook()["cells"]
    assert [c["cell_type"] for c in cells[:2]] == ["code", "code"]
    install = "".join(cells[0]["source"])
    assert '%pip install -q "oss-backtest-kit==0.2.0"' in install
    scope = {}
    exec(compile("".join(cells[1]["source"]), "<first calculation>", "exec"), scope)
    report = scope["report"]
    assert capsys.readouterr().out == f"# Synthetic demo\n\nNot a trading result.\n\n{report.to_markdown()}\n"
    assert report.overall == "fail" and report.n_obs == 365 and report.n_trials == 40
    assert report.metric("dsr").shown == "0.297" and report.metric("pbo").shown == "0.79"
    sample = (ROOT / "examples" / "checkup_sample.md").read_text(encoding="ascii")
    assert sample.endswith(report.to_markdown())


def test_notebook_code_cells_run_offline_without_the_install_cell(no_network):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    sources = ["".join(c["source"]) for c in _notebook()["cells"] if c["cell_type"] == "code"]
    assert sources[0].lstrip().startswith("#") and "%pip install" in sources[0]
    scope = {"__name__": "nb"}
    buf = io.StringIO()
    with redirect_stdout(buf):
        for src in sources[1:]:
            exec(compile(src, "<cell>", "exec"), scope)
    assert "best variant (fast, slow): (10, 30)" in buf.getvalue()
    assert np.isclose(scope["dsr_value"], equity_psr_dsr.compute()["dsr"])


def test_freqtrade_checkup_documented_command(tmp_path):
    doc = (ROOT / "examples" / "freqtrade_checkup.md").read_text(encoding="ascii")
    assert "Existing output files are overwritten." in doc
    assert "Use new output filenames or an empty output directory" in doc
    command = re.search(r"```bash\n(.*?)\n```", doc, re.S)
    assert command
    argv = shlex.split(command.group(1).replace("\\\n", ""))
    assert argv.pop(0) == "PYTHONPATH=src"
    assert argv[:3] == ["python", "-m", "oss_backtest_kit.checkup"]
    assert argv[3] == ("tests/data/real_freqtrade_2026_10_futures/"
                       "backtest-result-2026-11-24_03-53-16.json")
    argv[0], argv[3] = sys.executable, str(ROOT / argv[3])
    run = subprocess.run(argv, cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert run.stderr == ""
    markdown = (tmp_path / "freqtrade-checkup.md").read_text(encoding="ascii")
    html = (tmp_path / "freqtrade-checkup.html").read_text(encoding="ascii")
    assert run.stdout.rstrip() == markdown.rstrip()
    excerpt = re.search(r"```text\n(.*?)\n```", doc, re.S)
    assert excerpt
    assert all(line in markdown for line in excerpt.group(1).splitlines())
    assert "43 returns (2026-10-10 to 2026-11-21)" in html
    assert ('<td>PBO (backtest overfitting)</td><td>n/a</td>'
            '<td><span class="v info">- INFO</span></td>') in html
    for rendered in (markdown, html):
        assert "Equity basis: realised: built from closed trades only" in rendered
        assert "Open positions are not marked to market" in rendered
        assert "No deflation applied" in rendered
    readme = (ROOT / "README.md").read_text(encoding="ascii")
    assert "https://github.com/ww7411/oss-backtest-kit/blob/main/examples/freqtrade_checkup.md" in readme


def test_b4_1_example_runs_offline(tmp_path, capsys):
    import socket
    real = socket.socket.connect
    def no_net(*a, **k):
        raise AssertionError("the example must not touch the network")
    socket.socket.connect = no_net
    try:
        assert checkup_demo.main(["--out-dir", str(tmp_path)]) == 0
        again = checkup_demo.run()
    finally:
        socket.socket.connect = real
    out = capsys.readouterr().out
    assert out.count("# Overfitting checkup") == 2 and "cannot show that a strategy will make money" in out
    assert "Group: overfitted (overall: FAIL)" in out and "Group: robust (overall: PASS)" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["overfitted.html", "overfitted.md", "robust.html", "robust.md"]
    first = checkup_demo.run()
    assert again["robust"].to_markdown() == first["robust"].to_markdown()   # fixed seed
    assert first["overfitted"].metric("dsr").verdict == "fail"
    assert first["robust"].metric("dsr").verdict == "pass" and first["robust"].metric("pbo").verdict == "pass"
