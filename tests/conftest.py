import pytest

from search.config import get_settings


@pytest.fixture(autouse=True)
def request_log_in_tmp(tmp_path, monkeypatch):
    """Tests never write to the real request, shadow or trace logs (data/logs/)."""
    path = tmp_path / "requests.jsonl"
    monkeypatch.setattr(get_settings().serve, "request_log_path", path)
    monkeypatch.setattr(get_settings().serve, "shadow_log_path", tmp_path / "shadow.jsonl")
    monkeypatch.setattr(get_settings().serve, "trace_log_path", tmp_path / "traces.jsonl")
    return path
