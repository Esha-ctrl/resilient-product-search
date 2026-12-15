import pytest

from search.config import get_settings


@pytest.fixture(autouse=True)
def request_log_in_tmp(tmp_path, monkeypatch):
    """Tests never write to the real request log (data/logs/)."""
    path = tmp_path / "requests.jsonl"
    monkeypatch.setattr(get_settings().serve, "request_log_path", path)
    return path
