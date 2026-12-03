"""Offline checks of the HTTP limit and the Space deployment contract."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version

WEB = Path(__file__).resolve().parents[1]


def test_http_upload_limit_is_20_mib():
    config = tomllib.loads((WEB / ".streamlit/config.toml").read_text())
    assert config["server"]["maxUploadSize"] == 20
    assert config["browser"]["gatherUsageStats"] is False


def test_streamlit_minimum_supports_upload_limit():
    requirements = [Requirement(line) for line in (WEB / "requirements.txt").read_text().splitlines()]
    streamlit = next(r for r in requirements if r.name == "streamlit")
    lower_bounds = [Version(s.version) for s in streamlit.specifier if s.operator == ">="]
    assert lower_bounds and max(lower_bounds) >= Version("1.53")
    assert "1.53" in streamlit.specifier and "2" not in streamlit.specifier
    kit = next(r for r in requirements if r.name == "oss-backtest-kit")
    assert str(kit.specifier) == "==0.4.0"


def test_dev_requirements_and_readme_acceptance_command():
    lines = (WEB / "requirements-dev.txt").read_text().splitlines()
    assert "-r requirements.txt" in lines
    requirements = {r.name: r for r in map(Requirement, (s for s in lines if not s.startswith("-r ")))}
    assert "pytest" in requirements
    streamlit = requirements["streamlit"]
    assert max(Version(s.version) for s in streamlit.specifier if s.operator == ">=") >= Version("1.56")
    assert "1.56" in streamlit.specifier and "1.55.9" not in streamlit.specifier
    readme = (WEB / "README.md").read_text()
    install = "pip install -r web/requirements-dev.txt"
    acceptance = "PYTHONPATH=src:web python3 -m pytest web/tests tests -q"
    assert install in readme and acceptance in readme
    assert readme.index(install) < readme.index(acceptance)


def test_docker_space_has_root_entrypoint_and_server_config():
    readme = (WEB / "README.md").read_text()
    lines = readme.splitlines()
    assert lines[0] == "---"
    metadata = {}
    for line in lines[1:lines.index("---", 1)]:
        key, separator, value = line.partition(":")
        assert separator and key not in metadata
        metadata[key] = value.split("#", 1)[0].strip()
    assert metadata["sdk"] == "docker" and metadata["app_port"] == "8501"
    docker = (WEB / "Dockerfile").read_text().splitlines()
    assert "FROM python:3.12-slim" in docker and "WORKDIR /home/user/app" in docker
    assert "RUN useradd -m -u 1000 user" in docker and "ENV HOME=/home/user" in docker
    assert "USER user" in docker and docker.index("USER user") < docker.index("WORKDIR /home/user/app")
    assert "ENV PATH=/home/user/.local/bin:$PATH" in docker
    assert "COPY --chown=user requirements.txt /home/user/app/requirements.txt" in docker
    assert "RUN pip install --no-cache-dir -r requirements.txt" in docker
    assert "COPY --chown=user app.py core.py /home/user/app/" in docker
    assert "COPY --chown=user .streamlit/config.toml /home/user/app/.streamlit/config.toml" in docker
    assert "EXPOSE 8501" in docker
    command = json.loads(next(line[4:] for line in docker if line.startswith("CMD ")))
    assert command == ["streamlit", "run", "app.py", "--server.port=8501",
                       "--server.address=0.0.0.0"]
    for name in ("README.md", "Dockerfile", "app.py", "core.py", "requirements.txt",
                 ".streamlit/config.toml"):
        assert (WEB / name).is_file() and name in readme
    assert "cd web" in readme


def test_space_root_import_demo_and_effective_server_limit(tmp_path):
    for name in ("app.py", "core.py", ".streamlit/config.toml"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((WEB / name).read_bytes())
    script = """
from pathlib import Path
import app
from streamlit import config
from streamlit.testing.v1 import AppTest
assert app.core.__file__ == str(Path('core.py').resolve())
assert config.get_option('server.maxUploadSize') == 20
assert config.get_option('browser.gatherUsageStats') is False
page = AppTest.from_file('app.py', default_timeout=30).run()
page.button[1].click().run()
assert not page.exception and not page.error
assert any('0.297' in item.value and 'FAIL' in item.value for item in page.markdown)
assert page.get('download_button')
"""
    result = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path,
                            env=dict(os.environ, PYTHONPATH=str(WEB.parent / "src")),
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
