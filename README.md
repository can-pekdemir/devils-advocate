# devils-advocate

Type a decision. Two agents argue the two sides, a judge scores the *arguments*, and you get the one
question you've been avoiding.

```console
$ devils-advocate "Should I quit my job to start my own company?"
```

```text
# Devil's advocate: Should I quit my job to start my own company?

- A: Quit now and start the company full-time
- B: Keep the job and build on nights and weekends for six more months

B, round 1: You have not yet shown a single paying customer. Quitting with no revenue turns every
setback into a rent problem. [...]

| criterion   | A    | B    |
| specificity | 3.0  | 4.0  |
| rebuttal    | 3.0  | 4.0  |
| honesty     | 2.0  | 4.0  |
| relevance   | 4.0  | 4.0  |
| total       | 12.0 | 16.0 |

The case for B was stronger (margin 4.0 of 20).

## The question you're avoiding
How many months can you really live on your savings, and have you told anyone that number out loud?
```

> `devils-advocate --demo` runs this exact example offline. **The debate text and scores in the demo are
> scripted**, not generated; the framing, stopping rules, position swapping and scoring math around them
> are the real code. A live run uses your API key and produces different text.

## How it works

```
decision ─▶ frame into option A / option B ─▶ debate (A, B, A, B …) ─▶ judge ×2 (sides swapped) ─▶ report
```

1. **Frame.** The decision becomes two concrete options (or pass your own with `--options A B`).
2. **Debate.** Two agents alternate, each rebutting the other. Hard stop conditions, all deterministic:
   max rounds (1-5), a side passing, a side repeating itself (word-set similarity ≥ 0.8), or a character
   budget. Round 1 always completes so the judge always sees both sides.
3. **Judge.** Scores each side 1-5 on *specificity, rebuttal, honesty, relevance*. Totals and margins are
   computed in code. The judge is told not to choose an option and never learns which side is A or B.
4. **Report.** Transcript, scorecard, what the choice hinges on, and the question you're avoiding.

## Design choices worth a look

- **LLM judges have position bias, so the judge runs twice with the sides swapped** (X/Y labels flip
  between passes) and the scores are averaged. If the two passes disagree about who won, the report says
  the scores are noise instead of presenting a fake winner. A test simulates a judge that always favors
  "X" and checks that the bias cancels and is flagged.
- **It scores argument quality, not the decision.** "The case for B was stronger" means B was argued
  better, not that B is right. The report says so, and "too close to call" is a first-class result.
- **Stopping rules are code, not vibes.** Debates can't run away, loop, or cut off B's opening.
- **Untrusted text is delimited** in every prompt, and the system prompts say to ignore instructions
  inside it.
- **It declines crises.** Self-harm language is caught before any model call (and the framing step can
  decline too), with a pointer to 988 / findahelpline.com and exit code 3, instead of staging a debate.

## Install and run

```bash
pip install -e .
export ANTHROPIC_API_KEY=...

devils-advocate "Should I move to Lisbon?" -c "I have 5 months of savings and a remote job"
devils-advocate "Where to live?" --options "Berlin" "Lisbon" --rounds 3
devils-advocate "Should I quit?" -f json --log run.jsonl     # JSON report + JSONL event log
devils-advocate --demo
```

Model: `--model` or `$DEVILS_ADVOCATE_MODEL` (default `claude-sonnet-5-5`). Exit codes: 0 ok, 2 error,
3 declined.

## Limitations

- The judge is an LLM. Swapping sides cancels *order* bias, not *style* bias (it may like confident
  prose), and it can't verify facts either side asserts. Treat the scorecard as a prompt for thinking.
- Two agents only know what you tell them. Vague input gets generic arguments; use `--context`.
- The crisis filter is a keyword backstop plus a model check. It will miss some phrasings and can
  false-positive on, say, a film title. It is not a safety system.
- Tested with scripted backends and the real SDK against a mock server; no live-model evaluation yet.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

MIT licensed.
