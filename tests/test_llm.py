"""Tests for the LLM transports (app/llm.py)."""

from __future__ import annotations

import json

import pytest

from app import llm


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_API_STYLE",
        "LLM_MAX_TOKENS",
        "LLM_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)


# --- style selection --------------------------------------------------------


def test_the_style_is_inferred_from_a_puku_base_url(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api-cli.puku.sh/v1")
    assert llm.api_style() == "puku"


def test_the_style_defaults_to_openai(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    assert llm.api_style() == "openai"


def test_an_explicit_style_wins(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api-cli.puku.sh/v1")
    monkeypatch.setenv("LLM_API_STYLE", "openai")
    assert llm.api_style() == "openai"


def test_anthropic_is_an_alias_for_puku(monkeypatch):
    monkeypatch.setenv("LLM_API_STYLE", "anthropic")
    assert llm.api_style() == "puku"


# --- defaults ---------------------------------------------------------------


def test_the_puku_defaults(monkeypatch):
    monkeypatch.setenv("LLM_API_STYLE", "puku")
    assert llm._base_url() == llm.PUKU_BASE_URL
    assert llm._model() == llm.PUKU_MODEL


def test_the_openai_defaults(monkeypatch):
    monkeypatch.setenv("LLM_API_STYLE", "openai")
    assert llm._base_url() == "https://api.openai.com/v1"
    assert llm._model() == "gpt-4o-mini"


def test_a_bad_max_tokens_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_MAX_TOKENS", "not-a-number")
    assert llm._max_tokens() == 1200


def test_a_bad_timeout_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "nope")
    assert llm._timeout() == 20.0


def test_a_zero_timeout_is_raised_to_the_floor(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0")
    assert llm._timeout() == 0.5


# --- reply parsing ----------------------------------------------------------


def test_anthropic_text_is_read_from_the_content_blocks():
    body = {"content": [{"type": "text", "text": '{"a":1}'}]}
    assert llm._anthropic_text(body) == '{"a":1}'


def test_anthropic_text_joins_several_blocks():
    body = {"content": [{"type": "text", "text": '{"a":'}, {"type": "text", "text": "1}"}]}
    assert llm._anthropic_text(body) == '{"a":1}'


def test_anthropic_text_accepts_a_plain_string():
    assert llm._anthropic_text({"content": '{"a":1}'}) == '{"a":1}'


def test_anthropic_text_falls_back_to_a_flat_field():
    assert llm._anthropic_text({"text": '{"a":1}'}) == '{"a":1}'
    assert llm._anthropic_text({"output_text": '{"a":1}'}) == '{"a":1}'


def test_anthropic_text_of_an_unknown_shape_is_an_empty_object():
    assert llm._anthropic_text({}) == "{}"


def test_parse_json_reads_plain_json():
    assert llm.parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_unwraps_a_fenced_block():
    raw = '```json\n{"a": 1}\n```'
    assert llm.parse_json(raw) == {"a": 1}


def test_parse_json_unwraps_a_fenced_block_without_a_language():
    raw = '```\n{"a": 1}\n```'
    assert llm.parse_json(raw) == {"a": 1}


def test_parse_json_finds_the_object_in_surrounding_text():
    raw = 'Here is the rule:\n{"a": 1}\nHope that helps.'
    assert llm.parse_json(raw) == {"a": 1}


def test_parse_json_of_an_empty_reply_is_an_empty_object():
    assert llm.parse_json("") == {}
    assert llm.parse_json("   ") == {}


def test_parse_json_raises_when_there_is_no_json():
    with pytest.raises(ValueError):
        llm.parse_json("there is no json here")


def test_parse_json_raises_when_the_json_is_not_an_object():
    with pytest.raises(ValueError):
        llm.parse_json("[1, 2, 3]")


def test_parse_json_raises_on_broken_json():
    with pytest.raises(ValueError):
        llm.parse_json('{"a": ')


# --- the prompt -------------------------------------------------------------


def test_the_system_prompt_formats_without_a_key_error():
    """The prompt carries literal JSON braces; they must survive .format()."""
    from app.compiler import (
        BUILTIN_KEYWORDS,
        EVENT_KEYWORD_LIST,
        FEATURE_KEYWORDS,
        SYSTEM_PROMPT,
    )

    prompt = SYSTEM_PROMPT.format(
        builtins=", ".join(BUILTIN_KEYWORDS),
        features=", ".join(FEATURE_KEYWORDS),
        event_paths=", ".join(EVENT_KEYWORD_LIST),
    )
    assert '{"when": <cond>' in prompt
    assert "{{" not in prompt
    assert "}}" not in prompt
    # The two worked examples must be valid JSON.  (The first block after
    # "JSON:" is the schema template, which has <cond> placeholders.)
    blocks = prompt.split("JSON:\n")[2:]
    assert len(blocks) == 2
    for block in blocks:
        candidate = block.split("\n\n")[0].strip()
        json.loads(candidate)
