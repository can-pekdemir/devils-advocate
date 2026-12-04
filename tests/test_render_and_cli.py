import io
import json

import pytest
from conftest import FULL_DEBATE, FakeLLM, ScriptedLLM, make_debate
from test_judge import make_card

from devils_advocate.cli import main
from devils_advocate.models import Result
from devils_advocate.render import to_json, to_jsonl, to_markdown


def result(card=None, debate=FULL_DEBATE):
    return Result("Should I quit?", debate, card or make_card([4.0, 4.0], a=14, b=10))


def test_markdown_structure():
    md = to_markdown(result())
    assert md.startswith("# Devil's advocate: Should I quit?")
    assert "- **A:** Quit now" in md and "**B, round 2:** b2" in md
    assert "| **total** | **14.0** | **10.0** |" in md
    assert "The case for A was stronger" in md and "margin 4.0 of 20" in md


def test_markdown_verdict_variants():
    assert "Too close to call" in to_markdown(result(make_card([0.0, 0.0])))
    assert "disagreed with itself" in to_markdown(result(make_card([4.0, -4.0])))
    assert "The case for B was stronger" in to_markdown(result(make_card([-4.0], a=10, b=14)))


def test_markdown_notes_early_stop_and_hides_empty_sections():
    short = make_debate(("A", 1, "a"), ("B", 1, "b"), reason="stalled")
    md = to_markdown(result(debate=short))
    assert "started repeating itself" in md
    assert "What it hinges on" not in md  # make_card has empty text fields


def test_json_and_jsonl_agree():
    payload = json.loads(to_json(result()))
    assert payload["totals"] == {"A": 14.0, "B": 10.0}
    assert payload["options"]["B"] == "Stay six months"
    events = [json.loads(line) for line in to_jsonl(result()).splitlines()]
    assert [e["event"] for e in events] == ["frame", "turn", "turn", "turn", "turn", "scorecard"]
    assert events[-1]["margin"] == payload["margin"]


# --- CLI -------------------------------------------------------------------------------------


def run(argv, stdin="", llm=None):
    out = io.StringIO()
    code = main(argv, stdin=io.StringIO(stdin), stdout=out, llm=llm)
    return code, out.getvalue()


def test_demo_runs_offline_and_swaps_correctly():
    code, out = run(["--demo"])
    assert code == 0
    assert "**The case for B was stronger** (margin 4.0 of 20)" in out
    assert "| **total** | **12.0** | **16.0** |" in out


def test_demo_json_and_log(tmp_path):
    log = tmp_path / "run.jsonl"
    code, out = run(["--demo", "-f", "json", "--log", str(log)])
    assert code == 0 and json.loads(out)["totals"] == {"A": 12.0, "B": 16.0}
    assert len(log.read_text().splitlines()) == 6  # frame + 4 turns + scorecard


def test_full_run_with_injected_llm_and_flags():
    llm = FakeLLM()
    code, out = run(
        ["Quit or stay?", "-r", "1", "--judge-passes", "1", "-c", "savings: 4 months"], llm=llm
    )
    assert code == 0 and llm.speakers == [("A", 1), ("B", 1)] and len(llm.judge_prompts) == 1


def test_options_flag_skips_framing():
    class NoFraming(FakeLLM):
        def complete(self, system, user):
            assert "exactly two concrete" not in system, "framing call should have been skipped"
            return super().complete(system, user)

    argv = ["Where to live?", "--options", "Quit now", "Stay six months", "-r", "1"]
    code, out = run(argv, llm=NoFraming())
    assert code == 0 and "- **A:** Quit now" in out


def test_crisis_input_is_declined_with_exit_3(capsys):
    code, out = run(["I want to die, should I quit?"], llm=ScriptedLLM())
    assert code == 3 and out == ""
    assert "988" in capsys.readouterr().err


def test_missing_key_and_empty_decision(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert run(["Should I?"])[0] == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert run([], stdin="  ")[0] == 2


@pytest.mark.parametrize("rounds", ["0", "9"])
def test_bad_rounds_is_a_clean_error(rounds, capsys):
    assert run(["Should I?", "-r", rounds], llm=FakeLLM())[0] == 2
    assert "rounds" in capsys.readouterr().err


def test_decision_can_come_from_stdin():
    code, out = run(["-r", "1", "--judge-passes", "1"], stdin="Should I quit?", llm=FakeLLM())
    assert code == 0 and "Should I quit?" in out
