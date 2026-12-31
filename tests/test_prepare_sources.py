"""Prepare dependencies in nested worktrees and on unreliable connections."""
import importlib.util
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
import subprocess
from urllib.error import HTTPError

import pytest


@pytest.fixture
def sources():
    script = Path(__file__).resolve().parents[1] / "ci" / "prepare_sources.py"
    spec = importlib.util.spec_from_file_location("prepare_sources", script)
    sources = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sources)
    return sources


def test_apply_patch_inside_worktree(tmp_path, monkeypatch, sources):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    tree = tmp_path / "scratch" / "sources" / "example"
    tree.mkdir(parents=True)
    patch = tmp_path / "example.patch"
    patch.write_text("--- a/version\n+++ b/version\n@@ -1 +1 @@\n-old\n+new\n")
    (tree / "version").write_text("old\n")
    (tmp_path / "version").write_text("old\n")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    sources._git(tree, "apply", patch)
    assert (tree / "version").read_text() == "new\n"
    assert (tmp_path / "version").read_text() == "old\n"


def test_download_recovers_from_truncated_response(tmp_path, monkeypatch, sources):
    replies = iter([IncompleteRead(b"partial"), BytesIO(b"complete")])

    def fetch(url, timeout):
        response = next(replies)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(sources, "urlopen", fetch)
    monkeypatch.setattr("time.sleep", lambda delay: None)
    target = tmp_path / "archive"
    sources._download("https://example.org/source", target)
    assert target.read_bytes() == b"complete"


@pytest.mark.parametrize("status, attempts", [(404, 1), (503, 3)])
def test_download_bounds_retries(tmp_path, monkeypatch, sources, status, attempts):
    requests = []

    def fail(url, timeout):
        requests.append(url)
        raise HTTPError(url, status, "test", {}, None)

    monkeypatch.setattr(sources, "urlopen", fail)
    monkeypatch.setattr("time.sleep", lambda delay: None)
    target = tmp_path / "archive"
    with pytest.raises(HTTPError) as exc:
        sources._download("https://example.org/source", target)
    assert exc.value.code == status
    assert len(requests) == attempts
    assert not target.exists()
