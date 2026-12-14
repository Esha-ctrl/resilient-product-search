import pytest

from search.config import DatasetConfig
from search.ingest.esci import ChecksumError, fetch_verified

LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a\n"
    "size 51286808\n"
)


def test_lfs_pointer_file_is_rejected(tmp_path):
    """Runbook case 1: a Git LFS pointer instead of the real parquet must fail loudly."""
    cfg = DatasetConfig(raw_dir=tmp_path)
    (tmp_path / cfg.examples.name).write_text(LFS_POINTER)
    with pytest.raises(ChecksumError):
        fetch_verified(cfg, cfg.examples)


def test_download_url_uses_lfs_media_host_and_pinned_commit():
    cfg = DatasetConfig()
    url = cfg.url(cfg.examples)
    assert url.startswith("https://media.githubusercontent.com/media/amazon-science/esci-data/")
    assert cfg.commit in url
