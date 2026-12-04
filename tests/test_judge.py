import json

import pytest
from conftest import FULL_DEBATE, OPT_A, OPT_B, FakeLLM, ScriptedLLM, make_debate

from devils_advocate.errors import LLMFormatError
from devils_advocate.judge import judge
from devils_advocate.models import Scorecard


def scores(values=(3, 3, 3, 3)):
    return dict(zip(("specificity", "rebuttal", "honesty", "relevance"), values, strict=True))


def reply(x=(3, 3, 3, 3), y=(3, 3, 3, 3), factor="f", question="q"):
    return json.dumps(
        {"X": scores(x), "Y": scores(y), "deciding_factor": factor, "unasked_question": question}
    )


def test_scores_map_back_to_the_real_sides_despite_swapped_labels():
    llm = FakeLLM(quality={"A": (2, 2, 2, 2), "B": (4, 4, 4, 4)})
    card = judge(llm, "q", FULL_DEBATE, passes=2)
    assert card.total("A") == 8 and card.total("B") == 16  # not scrambled by the swap
    assert card.pass_margins == (-8.0, -8.0)
    assert not card.unstable


def test_labels_are_swapped_between_passes():
    llm = FakeLLM()
    judge(llm, "q", FULL_DEBATE, passes=2)
    first, second = llm.judge_prompts
    assert f"Position X: {OPT_A}" in first and f"Position Y: {OPT_B}" in first
    assert f"Position X: {OPT_B}" in second and f"Position Y: {OPT_A}" in second
    assert "[X, round 1] a1" in first and "[Y, round 1] a1" in second


def test_judge_never_sees_which_side_is_a_or_b():
    llm = FakeLLM()
    judge(llm, "q", FULL_DEBATE, passes=1)
    assert "[A," not in llm.judge_prompts[0] and "[B," not in llm.judge_prompts[0]


def test_order_bias_cancels_and_is_flagged():
    llm = FakeLLM(biased_to_x=True)  # always favors whoever is labeled X
    card = judge(llm, "q", FULL_DEBATE, passes=2)
    assert card.total("A") == card.total("B") == 12
    assert card.close and card.unstable
    assert card.pass_margins == (16.0, -16.0)


def test_single_pass_is_allowed():
    llm = FakeLLM()
    card = judge(llm, "q", FULL_DEBATE, passes=1)
    assert len(llm.judge_prompts) == 1 and len(card.pass_margins) == 1


@pytest.mark.parametrize("passes", [0, 3])
def test_pass_count_validated(passes):
    with pytest.raises(ValueError):
        judge(ScriptedLLM(), "q", FULL_DEBATE, passes=passes)


def test_both_sides_must_have_argued():
    with pytest.raises(ValueError):
        judge(ScriptedLLM(), "q", make_debate(("A", 1, "only a")))


def test_schema_slip_gets_one_fresh_attempt():
    llm = ScriptedLLM(reply(x=(9, 3, 3, 3)), reply())
    assert judge(llm, "q", FULL_DEBATE, passes=1).total("A") == 12
    assert len(llm.calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        reply(x=(0, 3, 3, 3)),
        reply(y=(3, 3, 3, 6)),
        json.dumps({"X": scores(), "deciding_factor": "x"}),  # Y missing
        json.dumps({"X": {"specificity": "high"}, "Y": scores()}),
        json.dumps({"X": {**scores(), "honesty": True}, "Y": scores()}),
        "[]",
    ],
)
def test_invalid_scores_raise_after_retry(bad):
    with pytest.raises(LLMFormatError):
        judge(ScriptedLLM(bad, bad), "q", FULL_DEBATE, passes=1)


def test_text_fields_fall_back_to_the_second_pass_when_first_is_empty():
    llm = ScriptedLLM(reply(factor="", question=""), reply(factor="hinge", question="why?"))
    card = judge(llm, "q", FULL_DEBATE, passes=2)
    assert (card.deciding_factor, card.unasked_question) == ("hinge", "why?")


def make_card(margins, a=12.0, b=12.0):
    per_side = lambda total: {"specificity": total, "rebuttal": 0, "honesty": 0, "relevance": 0}  # noqa: E731
    return Scorecard({"A": per_side(a), "B": per_side(b)}, tuple(margins), "", "")


def test_scorecard_thresholds():
    assert make_card([1.0], a=10, b=9).close  # margin exactly 1.0 counts as close
    assert not make_card([1.5], a=10.5, b=9).close
    assert make_card([4.0, -4.0]).unstable
    assert not make_card([4.0, 0.5]).unstable  # a near-zero pass isn't a disagreement
    assert not make_card([4.0, 5.0]).unstable
