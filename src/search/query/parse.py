"""Rule-based query parsing: normalisation, spelling correction, attribute extraction.

No ML. Spelling uses a catalog-derived lexicon (Norvig-style, edit distance 1).
Brands come from a catalog-derived gazetteer; colours and sizes from fixed lists/regexes.
All choices are deterministic (ties broken by term).
"""

import re
from dataclasses import dataclass, field

import psycopg

from search.text import tokenize

COLOURS = frozenset(
    [
        "black",
        "white",
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "purple",
        "pink",
        "brown",
        "grey",
        "gray",
        "silver",
        "gold",
        "beige",
        "navy",
        "teal",
        "turquoise",
        "maroon",
        "burgundy",
        "ivory",
        "cream",
        "tan",
        "khaki",
        "olive",
        "charcoal",
        "clear",
        "transparent",
        "multicolor",
        "multicolored",
        "rose",
        "coral",
        "lavender",
        "mint",
    ]
)

_UNITS = (
    r"oz|ounce|ounces|fl|lb|lbs|pound|pounds|inch|inches|in|ft|feet|foot|cm|mm|m|meter|meters|"
    r"gb|tb|mb|ml|l|liter|liters|litre|litres|pack|packs|pk|count|ct|pcs|pc|piece|pieces|"
    r"w|watt|watts|v|volt|volts|mah|qt|quart|gallon|gallons|gal|g|gram|grams|kg|x"
)
_SIZE_WITH_UNIT_RE = re.compile(rf"\b(\d+(?:\.\d+)?)\s?({_UNITS})\b")
_SIZE_WORD_RE = re.compile(r"\bsize\s+([a-z0-9.]+)\b")
_APPAREL_SIZE_RE = re.compile(r"\b(xxs|xs|xl|xxl|xxxl|[2-5]xl|small|medium|large|x-large)\b")
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_MAX_BRAND_TOKENS = 4


@dataclass(frozen=True)
class ParsedQuery:
    raw: str
    tokens: list[str]  # normalised tokens, before spelling correction
    search_tokens: list[str]  # tokens sent to BM25 (after correction)
    corrections: dict[str, str] = field(default_factory=dict)
    brand: str | None = None
    colours: list[str] = field(default_factory=list)
    sizes: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.search_tokens)

    @property
    def has_number(self) -> bool:
        return any(any(c.isdigit() for c in t) for t in self.tokens)


def edits1(word: str) -> set[str]:
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in _LETTERS]
    inserts = [a + c + b for a, b in splits for c in _LETTERS]
    return set(deletes + transposes + replaces + inserts)


class QueryParser:
    def __init__(
        self,
        lexicon: dict[str, int],
        brands: set[str],
        *,
        spelling: bool = True,
        min_token_len: int = 4,
    ) -> None:
        self.lexicon = lexicon
        self.brands = brands
        self.spelling = spelling
        self.min_token_len = min_token_len

    @classmethod
    def from_db(cls, conn: psycopg.Connection, **kwargs) -> "QueryParser":
        lexicon = dict(conn.execute("SELECT term, freq FROM lexicon").fetchall())
        brands = {b for (b,) in conn.execute("SELECT brand_norm FROM brands").fetchall()}
        return cls(lexicon, brands, **kwargs)

    def correct(self, token: str) -> str:
        """Return the most frequent lexicon term at edit distance 1, or the token itself."""
        if token in self.lexicon or len(token) < self.min_token_len or not token.isalpha():
            return token
        candidates = [c for c in edits1(token) if c in self.lexicon]
        if not candidates:
            return token
        return min(candidates, key=lambda c: (-self.lexicon[c], c))

    def find_brand(self, tokens: list[str]) -> str | None:
        """Longest brand n-gram in the query; earliest position wins ties."""
        for n in range(min(_MAX_BRAND_TOKENS, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                cand = " ".join(tokens[i : i + n])
                if cand in self.brands:
                    return cand
        return None

    def parse(self, raw: str) -> ParsedQuery:
        tokens = tokenize(raw)
        corrections: dict[str, str] = {}
        search_tokens = tokens
        if self.spelling:
            search_tokens = []
            for t in tokens:
                c = self.correct(t)
                if c != t:
                    corrections[t] = c
                search_tokens.append(c)
        joined = " ".join(search_tokens)
        sizes = [f"{m.group(1)} {m.group(2)}" for m in _SIZE_WITH_UNIT_RE.finditer(joined)]
        sizes += [f"size {m.group(1)}" for m in _SIZE_WORD_RE.finditer(joined)]
        sizes += [m.group(1) for m in _APPAREL_SIZE_RE.finditer(joined)]
        return ParsedQuery(
            raw=raw,
            tokens=tokens,
            search_tokens=search_tokens,
            corrections=corrections,
            brand=self.find_brand(search_tokens),
            colours=[t for t in search_tokens if t in COLOURS],
            sizes=sizes,
        )
