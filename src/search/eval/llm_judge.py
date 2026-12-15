"""LLM judge for unjudged search results (docs/principles.md §4.4). OFFLINE ONLY.

Never imported by the serving code (principle 3). Its labels are never mixed into the
official ESCI metrics and never used for training or tuning.

Determinism: pinned model ID + versioned prompt file + structured output + a cache of every
request and raw response (data/llm_judgements.jsonl). Results are reproduced by replaying the
cache (`offline=True`), not by calling the API again. Current Claude models reject
`temperature`, so sampling settings are not part of the contract.
"""

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from search.config import ROOT

log = logging.getLogger(__name__)

MODEL = "claude-opus-5-5"  # exact model ID, no alias
PROMPT_VERSION = "judge_v1"
PROMPT_PATH = Path(__file__).parent / "prompts" / f"{PROMPT_VERSION}.txt"
CACHE_PATH = ROOT / "data" / "llm_judgements.jsonl"
LABELS = ("E", "S", "C", "I")
FIELD_MAX_CHARS = 1500  # bound input size (and cost) for very long descriptions
MAX_TOKENS = 4000  # thinking is always on for this model; effort "low" keeps it short


class JudgeOutput(BaseModel):
    label: Literal["E", "S", "C", "I"]
    reason: str


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(LABELS)},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Pair:
    query_id: int
    query: str
    product_id: str
    title: str
    brand: str
    bullet_point: str
    description: str


class CacheMiss(RuntimeError):
    pass


def _clip(text: str | None) -> str:
    text = (text or "").strip()
    return text if len(text) <= FIELD_MAX_CHARS else text[:FIELD_MAX_CHARS] + " ..."


def render_prompt(pair: Pair, template: str | None = None) -> str:
    if template is None:
        template = PROMPT_PATH.read_text(encoding="utf-8")
    # Same bytes on every platform: a CRLF checkout must not change the prompt (cache key).
    template = template.replace("\r\n", "\n")
    return template.format(
        query=pair.query,
        title=_clip(pair.title),
        brand=_clip(pair.brand) or "(none)",
        bullet_point=_clip(pair.bullet_point) or "(none)",
        description=_clip(pair.description) or "(none)",
    )


def build_request(pair: Pair) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": render_prompt(pair)}],
        "output_config": {
            "effort": "low",
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
    }


def cache_key(request: dict) -> str:
    """Key on the exact request (model, prompt text, schema), plus the prompt version."""
    blob = json.dumps({"prompt_version": PROMPT_VERSION, **request}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def load_cache(path: Path = CACHE_PATH) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["key"]] = rec
    return out


def parse_label(response: dict) -> str | None:
    """Label from a raw response dict, or None for a refusal / unparseable output."""
    if response.get("stop_reason") != "end_turn":
        return None
    text = next((b["text"] for b in response.get("content", []) if b.get("type") == "text"), "")
    try:
        return JudgeOutput.model_validate_json(text).label
    except ValueError:
        return None


class Judge:
    def __init__(self, offline: bool = True, cache_path: Path = CACHE_PATH, client=None) -> None:
        self.offline = offline
        self.cache_path = cache_path
        self.cache = load_cache(cache_path)
        self._client = client
        self.calls = 0

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily: replaying the cache needs no SDK or key

            from search.config import get_settings

            s = get_settings()
            key, workspace = s.anthropic_api_key, s.anthropic_workspace_id
            self._client = anthropic.Anthropic(
                api_key=key.get_secret_value() if key else None,
                max_retries=5,
                default_headers={"anthropic-workspace-id": workspace} if workspace else None,
            )
        return self._client

    def judge(self, pair: Pair, purpose: str) -> dict:
        request = build_request(pair)
        key = cache_key(request)
        if key in self.cache:
            return self.cache[key]
        if self.offline:
            raise CacheMiss(f"no cached judgement for query {pair.query_id} / {pair.product_id}")
        response = self.client.messages.create(**request).model_dump(mode="json")
        self.calls += 1
        rec = {
            "key": key,
            "model": MODEL,
            "prompt_version": PROMPT_VERSION,
            "purpose": purpose,
            "query_id": pair.query_id,
            "product_id": pair.product_id,
            "request": request,
            "response": response,
            "label": parse_label(response),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.cache[key] = rec
        return rec

    def judge_all(self, pairs: Iterable[Pair], purpose: str) -> list[dict]:
        out = []
        for i, pair in enumerate(pairs, 1):
            out.append(self.judge(pair, purpose))
            if i % 25 == 0:
                log.info("%s: %d judged (%d API calls so far)", purpose, i, self.calls)
        return out
