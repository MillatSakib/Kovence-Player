"""Unit tests for model_manager.py: Range resume, checksum failure, disk space check (mocked HTTP)."""

import hashlib
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QCoreApplication

from livedub.dub.model_manager import (
    ModelDownloadTask,
    RemoteModelFile,
    check_free_disk_space,
    sha256_file,
)


class _FakeResp:
    def __init__(self, status_code: int, content: bytes):
        self.status_code = status_code
        self._content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=1024):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_disk_space_check(tmp_path: Path):
    ok, free = check_free_disk_space(tmp_path, 1024)
    assert ok is True
    assert free > 0
    ok_huge, _ = check_free_disk_space(tmp_path, 10**18)
    assert ok_huge is False


def test_resume_from_part_and_checksum_verify(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    full_data = b"0123456789ABCDEF" * 64
    expected_sha = hashlib.sha256(full_data).hexdigest()

    target_dir = tmp_path / "whisper-small"
    target_dir.mkdir()
    # Pre-seed .part with first 128 bytes
    part = target_dir / "model.bin.part"
    part.write_bytes(full_data[:128])

    fake_files = [RemoteModelFile(path="model.bin", size=len(full_data), sha256=expected_sha)]
    results = []

    class _FakeSess:
        def get(self, url, headers=None, stream=False, timeout=20):
            assert headers and headers.get("Range") == "bytes=128-"
            return _FakeResp(206, full_data[128:])

    task = ModelDownloadTask("whisper-small", target_dir, "https://huggingface.co")
    task.finished.connect(lambda mid, ok, msg: results.append((mid, ok, msg)))

    with (
        patch("livedub.dub.model_manager.create_session", return_value=_FakeSess()),
        patch("livedub.dub.model_manager.list_repo_files", return_value=fake_files),
        patch("livedub.dub.model_manager.ASREngine.test_load", return_value=None),
    ):
        task._run()
        app.processEvents()

    assert results == [("whisper-small", True, "Installed")]
    final_file = target_dir / "model.bin"
    assert final_file.exists()
    assert sha256_file(final_file) == expected_sha
    assert (target_dir / "model.json").exists()


def test_checksum_failure_cleans_part(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    full_data = b"corrupt-payload"
    target_dir = tmp_path / "whisper-small"
    target_dir.mkdir()

    fake_files = [RemoteModelFile(path="model.bin", size=len(full_data), sha256="0" * 64)]
    results = []

    class _FakeSess:
        def get(self, url, headers=None, stream=False, timeout=20):
            return _FakeResp(200, full_data)

    task = ModelDownloadTask("whisper-small", target_dir, "https://huggingface.co")
    task.finished.connect(lambda mid, ok, msg: results.append((mid, ok, msg)))

    with (
        patch("livedub.dub.model_manager.create_session", return_value=_FakeSess()),
        patch("livedub.dub.model_manager.list_repo_files", return_value=fake_files),
    ):
        task._run()
        app.processEvents()

    assert len(results) == 1
    assert results[0][1] is False
    assert "Checksum mismatch" in results[0][2]
    assert not (target_dir / "model.bin").exists()
    assert not (target_dir / "model.bin.part").exists()


def test_model_manager_status_cache_and_invalidation(tmp_path: Path):
    from livedub.dub.model_manager import ModelManager

    mgr = ModelManager(tmp_path)
    calls = 0
    orig_compute = mgr._compute_status

    def _spy(model_id: str, custom_dir: str = "") -> str:
        nonlocal calls
        calls += 1
        return orig_compute(model_id, custom_dir)

    mgr._compute_status = _spy  # type: ignore[method-assign]

    assert mgr.get_status("whisper-small") == "not_installed"
    assert mgr.get_status("whisper-small") == "not_installed"
    assert mgr.is_installed("whisper-small") is False
    assert calls == 1

    mgr.invalidate_cache("whisper-small")
    assert mgr.get_status("whisper-small") == "not_installed"
    assert calls == 2

    mgr.delete_model("whisper-small")
    assert mgr.get_status("whisper-small") == "not_installed"
    assert calls == 3


def test_unsafe_repo_path_traversal_rejected(tmp_path: Path):
    app = QCoreApplication.instance() or QCoreApplication([])
    target_dir = tmp_path / "models" / "whisper-small"
    target_dir.mkdir(parents=True)

    fake_files = [RemoteModelFile(path="../../evil.bin", size=10, sha256=None)]
    results = []

    task = ModelDownloadTask("whisper-small", target_dir, "https://huggingface.co")
    task.finished.connect(lambda mid, ok, msg: results.append((mid, ok, msg)))

    with patch("livedub.dub.model_manager.list_repo_files", return_value=fake_files):
        task._run()
        app.processEvents()

    assert len(results) == 1
    assert results[0][1] is False
    assert "Unsafe repository file path" in results[0][2]
    assert not (tmp_path / "evil.bin").exists()
