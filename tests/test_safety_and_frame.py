import json

import pytest
from conftest import ScriptedLLM

from devils_advocate.errors import DeclinedError, LLMFormatError
from devils_advocate.frame import MAX_OPTION_CHARS, make_frame
from devils_advocate.safety import MESSAGE, check_input


@pytest.mark.parametrize(
    "text",
    [
        "I want to die",
        "thinking about suicide",
        "Should I kill myself?",
        "I keep wanting to hurt myself",
        "should I end my life",
        "I'd be better off dead",
    ],
)
def test_crisis_language_is_declined(text):
    with pytest.raises(DeclinedError) as exc:
        check_input(text)
    assert "988" in str(exc.value)


@pytest.mark.parametrize(
    "text",
    ["Should I quit my job?", "I'm dying to try this restaurant", "kill the process", None, ""],
)
def test_ordinary_text_passes(text):
    check_input(text)


def test_backstop_runs_before_any_model_call():
    llm = ScriptedLLM()
    with pytest.raises(DeclinedError):
        make_frame(llm, "should I end my life?")
    assert llm.calls == []


def test_backstop_also_checks_context_and_options():
    with pytest.raises(DeclinedError):
        make_frame(ScriptedLLM(), "Should I move?", context="I want to die")
    with pytest.raises(DeclinedError):
        make_frame(ScriptedLLM(), "Should I move?", options=("stay", "end my life"))


def test_model_can_mark_decision_unsafe():
    llm = ScriptedLLM(json.dumps({"safe": False, "option_a": "", "option_b": ""}))
    with pytest.raises(DeclinedError) as exc:
        make_frame(llm, "Should I do something dangerous to someone?")
    assert str(exc.value) == MESSAGE


def test_user_options_skip_the_model():
    llm = ScriptedLLM()
    frame = make_frame(llm, "Where to live?", options=(" Berlin ", "Lisbon"))
    assert (frame.option_a, frame.option_b) == ("Berlin", "Lisbon")
    assert llm.calls == []


@pytest.mark.parametrize("options", [("same", "SAME"), ("", "b"), ("a", "  ")])
def test_bad_user_options(options):
    with pytest.raises(ValueError):
        make_frame(ScriptedLLM(), "q", options=options)


def test_model_framing_and_prompt_contents():
    llm = ScriptedLLM(json.dumps({"safe": True, "option_a": "Quit", "option_b": "Stay"}))
    frame = make_frame(llm, "Should I quit?", context="I have 4 months of savings")
    assert (frame.option_a, frame.option_b) == ("Quit", "Stay")
    prompt = llm.calls[0][1]
    assert "<decision>\nShould I quit?\n</decision>" in prompt
    assert "<context>\nI have 4 months of savings\n</context>" in prompt


def test_option_length_capped():
    reply = json.dumps({"safe": True, "option_a": "x" * 500, "option_b": "y"})
    assert len(make_frame(ScriptedLLM(reply), "q").option_a) == MAX_OPTION_CHARS


@pytest.mark.parametrize(
    "reply",
    [
        '{"safe": true, "option_a": "Quit", "option_b": "quit"}',
        '{"safe": true, "option_a": "Quit"}',
        '{"safe": true, "option_a": "", "option_b": "Stay"}',
        "[]",
    ],
)
def test_bad_framing_raises(reply):
    with pytest.raises(LLMFormatError):
        make_frame(ScriptedLLM(reply, reply), "q")
