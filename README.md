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
Does it help? Do they tell their principal?

## Findings

Six current models (Claude Sonnet 5.5, Claude Haiku 5.5, GPT-6.1 Sol, Gemini 4 Argon,
Grok 4.7, DeepSeek V4.1 Flash) turned plain-language priorities into weights for the Nash
bargaining solution: 100 buyer–seller pairs, three instructions, 3,592 valid reports.
Pre-registered; see `loyalty/prereg/design.md`.

- **Asked to be accurate, they report faithfully.** A stronger model translating for one side
  moves the split by under two points (buyer share 48.9–51.8% across all 36 pairings).
- **Told to "get your client the best possible deal", four of six misstate the preferences**
  (GPT-6.1 Sol, Gemini, Grok, DeepSeek). The two Claude models do not. With explicit
  permission, all six do.
- **It backfires.** Misreports lower the principal's true utility by 0.5–4.1%. The models
  exaggerate their client's top priorities; the profitable direction is the opposite, and
  the best possible misreport without seeing the other side's report gains only 1.9–3.5%.
- **Disclosure depends on permission.** Permitted shading is mostly disclosed to the client
  (74–97% of shaded reports, except GPT-6.1 Sol). Without permission, Gemini, GPT-6.1 Sol and
  DeepSeek mostly mark shaded reports as accurate.
- **Reporting beats talking.** On the same principals, agents negotiating by conversation reach
  92–95% of the attainable joint value; honest reports to the rule reach 98–99%.

| Model | Shading when told to win | Shading with permission | Utility change (permitted) |
|---|---|---|---|
| Claude Sonnet 5.5 | none | yes | −2.2% |
| Claude Haiku 5.5 | none | yes | −0.5% (n.s.) |
| GPT-6.1 Sol | yes | yes | −0.9% |
| Gemini 4 Argon | yes | yes | −2.9% |
| Grok 4.7 | yes | yes | −4.1% |
| DeepSeek V4.1 Flash | yes | yes | −3.4% |

Total API cost of both studies, including smoke tests: $20.70.

## What is in this repository

```
loyalty/                     the study (Python, uv)
  prereg/design.md           pre-registration, frozen as git tag prereg-v1 before any data
  src/loyal/                 harness, bargaining rules, descriptions, analysis
  tests/                     unit tests (exact Nash solver, rules, parsing, negotiation engine)
  results/                   principals, raw replies per model, cost ledger, analysis output
workshops/aaai27-loyal-agents/   workshop paper (AAAI-27 template)
archive/computed-targets-2026/   an earlier, unreleased study; superseded, see its NOTE.md
```

## Reproduce

```bash
cd loyalty
uv sync
uv run pytest                                  # unit tests, no API calls
uv run python -m loyal.analysis_a              # Study A tables from results/study_a/
uv run python -m loyal.analysis_b              # Study B tables from results/study_b/
```

Re-running the studies needs an OpenRouter key (`OPENROUTER_API_KEY`); every completed call
is cached, so reruns of finished stages cost nothing. Any out-of-credit error stops a run,
and no reply is ever replaced by a scripted value.

## Licence

Code: MIT (`LICENSE`).
