# Archived: "Computed Targets and the Middleman Protocol" (2026)

This folder holds an earlier, unreleased study of LLM negotiators (paper, code, data packet
and checkpoints). It was never posted to arXiv. It is kept for the record and is
**superseded** by the study in `loyalty/` at the root of this repository.

Reviews in November 2026 found errors that make several of its claims unreliable. Do not
cite numbers from `paper.tex` or the old `README.md` without checking them against this list.

## Known errors

1. **Middleman protocol, Nash solver.** `src/protocols/nash_bargaining.py` searched only
   corner allocations by fixed-point iteration and stopped without converging in 91 of the
   200 logged weight pairs. The exact solution gives buyer share 50.2% ± 5.3 and 99.5%
   efficiency, not 51.4% ± 18.7 and 96%. The conclusion that Nash is fragile to translation
   noise came from this bug.
2. **Offline replay** (`phase_b_offline.py`) drew fresh weights instead of the logged pairs.
3. **Efficiency** for language-channel rows used a maximum outside the feasible box
   (terms at 0 and 1 instead of 0.05 and 0.95), while protocol rows used the feasible one.
4. **Live LLMIO** (`modal_phase_b.py`) scored shares on the translated, not the true,
   weights, which made CoopBlend's 50/50 split hold by construction.
5. **Cross-model replay** is uninformative: the protocol never sees the agents' models.
6. **"Oracle paradox."** With true weights the blend formula proposes an exact equal split
   for any aggression level (algebra), not a convergence to Nash bargaining.
7. **Scripted fallback games.** When the OpenRouter account ran out of credit (HTTP 402),
   the engine silently replaced LLM moves with scripted ones. Most cross-model games and
   much of the DeepSeek R1 runs are scripted; Gemini 3 Pro runs contain parse-failure
   fallbacks; the live bias-parameter test is clean only for its first 32 games.
8. **Forced acceptance.** A final-round auto-accept closed most deals (150 of 200 in the
   unassisted Haiku arm), so outcomes partly reflect the rule, not the agents.
9. **Table 9, Opus.** The spread ratio is 0.90-0.92, not 1.09.
10. **Text-advice pilot.** No logs, N or variance; the advice came from near-chance
    opponent estimates, not accurate information.

`reanalysis.py` and `reanalysis.txt` reproduce items 1-6 and 9 from the data packet.
The main Claude 3.5 Haiku N=200 arms are clean (under 1% failed calls).
