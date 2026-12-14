"""LLM judge plumbing, tested with a fake client: no API calls, no key, no cost."""

import json
from pathlib import Path

import pytest

from search.eval import llm_judge as lj
from search.eval.metrics import cohen_kappa

PAIR = lj.Pair(7, "red running shoe", "B001", "Acme Runner", "Acme", "Light", "A red shoe")


def response(text: str, stop: str = "end_turn") -> dict:
    return {"stop_reason": stop, "content": [{"type": "text", "text": text}]}


class FakeMessages:
    def __init__(self, text: str) -> None:
        self.text, self.calls = text, []

    def create(self, **request):
        self.calls.append(request)
        text = self.text

        class R:
            def model_dump(self, mode="json"):
                return response(text)

        return R()


class FakeClient:
    def __init__(self, text: str) -> None:
        self.messages = FakeMessages(text)


def test_cohen_kappa_known_values():
    assert cohen_kappa(["E", "I", "E", "I"], ["E", "I", "E", "I"]) == pytest.approx(1.0)
    # Agreement no better than chance -> 0.
    assert cohen_kappa(["E", "E", "I", "I"], ["E", "I", "E", "I"]) == pytest.approx(0.0)
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa(["E"], [])


def test_parse_label_accepts_only_valid_structured_output():
    assert lj.parse_label(response('{"label": "S", "reason": "close"}')) == "S"
    assert lj.parse_label(response('{"label": "X", "reason": "?"}')) is None
    assert lj.parse_label(response("not json")) is None
    assert lj.parse_label(response('{"label": "E", "reason": ""}', stop="refusal")) is None


def test_request_is_pinned_and_has_no_sampling_params():
    req = lj.build_request(PAIR)
    assert req["model"] == "claude-opus-5-5"
    assert "temperature" not in req and "top_p" not in req
    assert req["output_config"]["format"]["schema"]["properties"]["label"]["enum"] == list(
        lj.LABELS
    )
    prompt = req["messages"][0]["content"]
    for field in ("red running shoe", "Acme Runner", "Light", "A red shoe"):
        assert field in prompt
    assert lj.cache_key(req) == lj.cache_key(lj.build_request(PAIR))


def test_long_fields_are_clipped():
    long = lj.Pair(1, "q", "p", "t", "b", "x" * 5000, "")
    prompt = lj.render_prompt(long)
    assert "x" * lj.FIELD_MAX_CHARS in prompt and "x" * (lj.FIELD_MAX_CHARS + 1) not in prompt


def test_live_call_is_cached_and_replayed_offline(tmp_path: Path):
    cache = tmp_path / "j.jsonl"
    client = FakeClient('{"label": "E", "reason": "matches"}')
    live = lj.Judge(offline=False, cache_path=cache, client=client)
    rec = live.judge(PAIR, "test")
    assert rec["label"] == "E" and live.calls == 1
    assert live.judge(PAIR, "test")["label"] == "E" and live.calls == 1  # served from cache
    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert stored["model"] == lj.MODEL and stored["prompt_version"] == lj.PROMPT_VERSION
    assert stored["request"]["messages"] and stored["response"]["content"]

    replay = lj.Judge(offline=True, cache_path=cache)
    assert replay.judge(PAIR, "test")["label"] == "E"
    with pytest.raises(lj.CacheMiss):
        replay.judge(lj.Pair(8, "other", "B002", "t", "b", "", ""), "test")


def test_serving_code_never_imports_the_judge_or_sdk():
    src = Path(__file__).parents[1] / "src" / "search"
    for path in [
        *(src / "serve").rglob("*.py"),
        src / "pipeline.py",
        *(src / "retrieve").rglob("*.py"),
    ]:
        text = path.read_text(encoding="utf-8")
        assert "llm_judge" not in text and "anthropic" not in text, path


def test_prompt_is_identical_with_crlf_line_endings():
    template = lj.PROMPT_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert lj.render_prompt(PAIR, template) == lj.render_prompt(
        PAIR, template.replace("\n", "\r\n")
    )
