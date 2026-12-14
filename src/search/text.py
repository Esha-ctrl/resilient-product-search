"""Text cleaning and normalisation shared by ingestion, indexing and query parsing."""

import html
import re
import unicodedata

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
# A token is a run of letters/digits, optionally with a decimal part ("2.5").
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def clean_field(value: str | None) -> str:
    """Clean a raw catalog field: strip HTML tags and entities, collapse whitespace."""
    if not value:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", value))
    return _WS_RE.sub(" ", text).strip()


def normalize(text: str) -> str:
    """Unicode NFKC, lower case, strip accents."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return unicodedata.normalize("NFKC", text)


def tokenize(text: str) -> list[str]:
    """Normalise and split into alphanumeric tokens."""
    return _TOKEN_RE.findall(normalize(text))
