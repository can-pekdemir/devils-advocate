import pytest
from conftest import ScriptedLLM

from devils_advocate.errors import LLMFormatError
from devils_advocate.llm import AnthropicLLM, complete_json, extract_json


def test_plain_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_fenced_json():
    assert extract_json('Sure!\n```json\n[{"a": 1}]\n```\nDone.') == [{"a": 1}]


def test_json_surrounded_by_prose():
    assert extract_json('Here you go: {"label": "supported"} hope that helps') == {
        "label": "supported"
    }


def test_fence_beats_stray_brackets_in_prose():
    assert extract_json('See [1] for details.\n```\n{"ok": true}\n```') == {"ok": True}


def test_no_json_raises():
    with pytest.raises(LLMFormatError):
        extract_json("I cannot help with that.")


def test_complete_json_retries_once_then_succeeds():
    llm = ScriptedLLM("not json", '{"ok": true}')
    assert complete_json(llm, "sys", "user") == {"ok": True}
    assert "not valid JSON" in llm.calls[1][1]


def test_complete_json_gives_up_after_retry():
    llm = ScriptedLLM("nope", "still nope")
    with pytest.raises(LLMFormatError):
        complete_json(llm, "sys", "user")
    assert len(llm.calls) == 2


class _Block:
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _Messages:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs

        class Reply:
            content = [_Block("text", "he"), _Block("thinking"), _Block("text", "llo")]

        return Reply()


class _Client:
    def __init__(self):
        self.messages = _Messages()


def test_anthropic_llm_joins_text_blocks_and_passes_params():
    client = _Client()
    llm = AnthropicLLM(model="m", max_tokens=5, client=client)
    assert llm.complete("sys", "hi") == "hello"
    assert client.messages.kwargs == {
        "model": "m",
        "max_tokens": 5,
        "system": "sys",
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_anthropic_llm_model_from_env(monkeypatch):
    monkeypatch.setenv("DEVILS_ADVOCATE_MODEL", "env-model")
    client = _Client()
    AnthropicLLM(client=client).complete("s", "u")
    assert client.messages.kwargs["model"] == "env-model"
