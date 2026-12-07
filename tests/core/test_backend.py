"""Backend detection: NPU fallback import and CPU-only warning."""

import torch
from loguru import logger

from npuslim.core import backend


class _FakeNpu:
    def __init__(self, available: bool = True) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


def _capture_loguru(level: str = "WARNING"):
    records = []
    handler_id = logger.add(lambda message: records.append(str(message)), level=level)
    return records, handler_id


def test_ensure_npu_backend_keeps_registered_backend(monkeypatch):
    monkeypatch.setattr(torch, "npu", _FakeNpu(True), raising=False)
    imported = []
    monkeypatch.setattr(
        backend, "_import_torch_npu", lambda: imported.append(True) or True
    )

    assert backend._ensure_npu_backend() is True
    assert imported == []


def test_ensure_npu_backend_imports_torch_npu_when_missing(monkeypatch):
    """TORCH_DEVICE_BACKEND_AUTOLOAD=0 leaves torch.npu unregistered."""
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: object())

    def _fake_import() -> bool:
        monkeypatch.setattr(torch, "npu", _FakeNpu(True), raising=False)
        return True

    monkeypatch.setattr(backend, "_import_torch_npu", _fake_import)

    assert backend._ensure_npu_backend() is True


def test_ensure_npu_backend_returns_false_without_package(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: None)

    assert backend._ensure_npu_backend() is False


def test_ensure_npu_backend_survives_find_spec_error(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)

    def _boom(name):
        raise ValueError("module __spec__ is None")

    monkeypatch.setattr(backend.importlib.util, "find_spec", _boom)

    assert backend._ensure_npu_backend() is False


def test_ensure_npu_backend_survives_import_failure(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(backend, "_import_torch_npu", lambda: False)

    assert backend._ensure_npu_backend() is False


def test_looks_like_ascend_host_from_env(monkeypatch):
    monkeypatch.setenv("ASCEND_HOME_PATH", "/usr/local/Ascend")
    assert backend._looks_like_ascend_host() is True


def test_looks_like_ascend_host_from_device_node(monkeypatch):
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.delenv("ASCEND_TOOLKIT_HOME", raising=False)
    monkeypatch.setattr(
        backend.os.path, "exists", lambda path: path == "/dev/davinci0"
    )
    assert backend._looks_like_ascend_host() is True


def test_handler_warns_when_ascend_host_has_no_npu(monkeypatch):
    monkeypatch.setattr(backend, "_ensure_npu_backend", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(backend, "_looks_like_ascend_host", lambda: True)

    records, handler_id = _capture_loguru()
    try:
        handler = backend.BackendHandler()
    finally:
        logger.remove(handler_id)

    assert handler.detected_name == "cpu"
    assert any("torch.npu is unavailable" in record for record in records)
