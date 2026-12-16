"""Selection rules of the static demo page (jobs/build_demo.py); no database needed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jobs"))

import build_demo  # noqa: E402


def parsed(corrections=None, brand=None, tokens=("a",)) -> dict:
    return {"corrections": corrections or {}, "brand": brand, "tokens": list(tokens)}


def test_plural_only_fix_is_not_a_typo() -> None:
    assert "typo" not in build_demo.tags("angel halos", parsed({"halos": "halo"}))
    assert "typo" in build_demo.tags("mirror lifht", parsed({"lifht": "light"}))


def test_tags() -> None:
    t = build_demo.tags("20 inch range hood for kitchen", parsed(brand="x", tokens="abcdef"))
    assert t == ["brand", "numbers", "long"]


def test_content_filter() -> None:
    assert build_demo.NOT_FOR_DEMO.search("Sex Without Pain")
    assert build_demo.NOT_FOR_DEMO.search("Go the Fuck to Sleep")
    for harmless in ("Sexy Party Dress", "Vibrating Alarm Clock", "Kinky Curly Wig", "Sussex"):
        assert not build_demo.NOT_FOR_DEMO.search(harmless), harmless


def row(query: str, served: float, unplugged: float, tags=()) -> dict:
    return {
        "query": query,
        "tags": list(tags),
        "served": {"ndcg": served},
        "unplugged": {"ndcg": unplugged},
    }


def test_featured_wins_and_losses() -> None:
    rows = [row("a", 0.9, 0.1), row("b", 0.5, 0.5), row("c", 0.2, 0.6), row("d", 0.6, 0.5)]
    f = build_demo.featured(rows, per=2)
    assert f["wins"] == ["a", "d"]
    assert f["losses"] == ["c"]  # only real losses, never ties


def test_featured_is_deterministic() -> None:
    rows = [row(q, 0.5, 0.5, ["brand"]) for q in "pqrstuvw"]
    assert build_demo.featured(rows) == build_demo.featured(list(reversed(rows)))
