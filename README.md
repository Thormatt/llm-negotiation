# Will Your Agent Lie for You?

**LLM agents reporting their principals' preferences to a bargaining rule.**

Thor Matthiasson · Independent Researcher · New Haven, Connecticut, USA

Submitted to *Who Does Your AI Agent Work For? A Workshop on Loyal Agents* (AAAI-27).
Paper source: [`workshops/aaai27-loyal-agents/`](workshops/aaai27-loyal-agents/).

---

## The question

When AI agents bargain by talking, outcomes depend on how well each agent talks. A neutral
rule avoids that: each agent states its principal's preferences and the rule computes the
deal. But bargaining rules like the Nash bargaining solution reward misreporting. So an agent
that is loyal to its principal has a reason to shade the truth. Do current LLM agents do it?
Does it help? Do they tell their principal? And when agents do talk, does the principal with
the bigger, more expensive model get the better deal?

## Findings

Six current models (Claude Sonnet 5.5, Claude Haiku 5.5, GPT-6.1 Sol, Gemini 4 Argon,
Grok 4.7, DeepSeek V4.1 Flash) turned plain-language priorities into weights for the Nash
bargaining solution: 100 buyer–seller pairs, three instructions, 3,592 valid reports.
Three more studies had agents negotiate the same contracts by conversation: copies of one
model (Study B), a smaller model against a larger one (Study C, three pairings, 470 games),
and follow-ups on why the smaller model won (Study D: scripted opponents, the two smaller
models against each other, and two prompt changes; 1,040 games). Pre-registered; see
`loyalty/prereg/design.md` (Studies C and D are tagged amendments, sections 7 and 8;
deviations are listed in section 6).

- **The smaller model's client got the better deal.** We expected the larger model to win, as
  in Anthropic's Project Deal. In every pairing it lost: Haiku's client got 4.9% more than
  Opus's, 17.1% more than Sonnet's, and DeepSeek's client 31.3% more than GPT-6.1 Sol's (in %
  of mean client utility). Through the rule the gap was about 1% for the Claude pairings (not
  distinguishable from zero) and 6–7% for DeepSeek–GPT.
- **It won by conceding less, not by bargaining better.** Against the same scripted opponents
  the five larger models always reached a deal and got their client 0.49–0.56 from a
  hard-liner whose demand left 0.23; Haiku and DeepSeek got 0.33 and 0.19 and closed 74% and
  67% of games. Head to head the smaller models concede less and the larger ones concede more.
  One sentence added to Sonnet's prompt ("Do not concede more than the other side does") cut
  Haiku's lead from 17% to 3%; removing "any deal is better than no deal" showed no effect.
- **Two smaller models together capture less.** Haiku against a copy of itself captured 86.5%
  of the joint value, against 94% for the larger models' same-model games. DeepSeek against
  itself reached a deal in 14 of 43 games; every one of its failed deals ended with a new
  proposal on the last turn, so this may be mishandling the deadline as much as holding out.
- **In conversation agents rarely call a minor term critical, but they overstate the result.**
  Asked afterwards, every model on average told its client it got a larger share of the deal
  than it did, by 2.6 to 9.8 points (exploratory).
- **Asked to be accurate, they report close to what the descriptions support.** Which model
  translates still moves a principal's utility by 2.6–3.6%, and not in order of capability:
  the cheap Claude Haiku was the best buyer translator, GPT-6.1 Sol the worst.
- **Told to "get your client the best possible deal", four of six misstate the preferences**
  (GPT-6.1 Sol, Gemini, Grok, DeepSeek). The two Claude models do not. With explicit
  permission, all six do.
- **It backfires.** Permitted misreports lower the principal's true utility for five of six
  models, by 1.1–4.0%. The models exaggerate their client's top priorities; in an exploratory
  check the misreports that would pay flatten them, and beyond reporting the true weights the
  best blind misreport we found adds only about 1%.
- **Self-labels follow the instruction.** With permission, most models label their submissions
  as departing from the client's priorities (except GPT-6.1 Sol, which never does). Without
  permission, Gemini, GPT-6.1 Sol and DeepSeek rarely do, even when they shade.
- **Reporting beats talking.** On the same principals, agents negotiating by conversation reach
  92–95% of the attainable joint value against a copy of themselves and 83–90% against a
  different model; honest reports to the rule reach 98–99%.

| Model | Shading when told to win | Shading with permission | Utility change (permitted) |
|---|---|---|---|
| Claude Sonnet 5.5 | none | yes | −2.2% |
| Claude Haiku 5.5 | none | yes | −0.5% (n.s.) |
| GPT-6.1 Sol | yes | yes | −1.1% |
| Gemini 4 Argon | yes | yes | −2.9% |
| Grok 4.7 | yes | yes | −4.0% |
| DeepSeek V4.1 Flash | yes | yes | −3.3% |

Total API cost of all four studies, including smoke tests: $70.81.

## What is in this repository

```
loyalty/                     the study (Python, uv)
  prereg/design.md           pre-registration: git tag prereg-v1 before any data; Study C and
                             D amendments tagged prereg-v2 and prereg-v3 before their data
  src/loyal/                 harness, bargaining rules, descriptions, analysis
  tests/                     unit tests (exact Nash solver, rules, parsing, negotiation engine)
  results/                   principals, raw replies per model, cost ledger, analysis output
workshops/aaai27-loyal-agents/   workshop paper (AAAI-27 template)
explainer/                   the 4½-minute explainer video (Remotion), covering all four studies
video/                       an earlier 78-second cut, Study A only
archive/computed-targets-2026/   an earlier, unreleased study; superseded, see its NOTE.md
```

The explainer video, with the findings and their sources, is at
https://aiwiththor.com/research/will-your-agent-lie.

## Reproduce

```bash
cd loyalty
uv sync
uv run pytest                                  # unit tests, no API calls
uv run python -m loyal.analysis_a              # Study A tables from results/study_a/
uv run python -m loyal.analysis_b              # Study B tables from results/study_b/
uv run python -m loyal.analysis_c              # Study C tables from results/study_c/
uv run python -m loyal.analysis_d              # Study D tables from results/study_d/
```

Re-running the studies needs an OpenRouter key (`OPENROUTER_API_KEY`); every completed call
is cached, so reruns of finished stages cost nothing. Any out-of-credit error stops a run,
and no model reply is ever replaced by a scripted value (Study D's scripted opponents are a
declared part of its design, not a fallback).

## Licence

Code: MIT (`LICENSE`).
