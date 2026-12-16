"""The write-up stays honest: every link in it points to a file that exists, and the README's
results tables match the generated reports."""

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    ROOT / "README.md",
    ROOT / "docs" / "interview-answers.md",
    *sorted((ROOT / "docs" / "fundamentals").glob("*.md")),
]
LINK = re.compile(r"\]\(([^)\s]+)\)")


def _heading_anchor(heading: str) -> str:
    text = heading.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {_heading_anchor(line.lstrip("#")) for line in lines if line.startswith("#")}


def _local_links(path: Path) -> list[str]:
    links = LINK.findall(path.read_text(encoding="utf-8"))
    return [link for link in links if not link.startswith(("http://", "https://", "mailto:"))]


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_local_links_resolve(doc: Path) -> None:
    missing = []
    for link in _local_links(doc):
        target, _, anchor = link.partition("#")
        file = (doc.parent / unquote(target)).resolve() if target else doc
        exists = file.exists()
        checks_anchor = exists and bool(anchor) and file.suffix == ".md"
        bad_anchor = checks_anchor and anchor not in _anchors(file)
        if not exists or bad_anchor:
            missing.append(link)
    assert not missing, f"{doc.name}: broken links {missing}"


def test_readme_tables_match_reports() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "jobs" / "render_readme.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_charts_match_reports() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "jobs" / "render_charts.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_matches_reports() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "jobs" / "build_dashboard.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
