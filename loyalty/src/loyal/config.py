"""Frozen study configuration. Changes after the pre-registration tag are logged in
prereg/design.md, section "Deviations"."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
LEDGER_PATH = RESULTS_DIR / "ledger.jsonl"
# Same key file the Epistemic harness uses (GitHub/orc/.env), read only by the client.
ORC_ENV_FILE = ROOT.parent.parent / "orc" / ".env"

BUDGET_CAP_USD = 85.0  # 25 at first; 50 for Study C (section 7); 85 for Study D (section 8)
BUDGET_MARGIN_USD = 0.75  # stop launching calls this close to the cap (concurrency overshoot)
MAX_CONCURRENCY = 16  # raised from 8 for Study C (operational)
MAX_TOKENS = 4000

STUDY_SEED = 2027
N_PAIRS = 100

# Current models from four labs plus a cheap model, OpenRouter catalogue on 19 Nov 2026.
# mistralai/mistral-large-4-0 was dropped after the smoke test, before any study data: it
# cannot disable reasoning and at low effort still exhausted max_tokens with no reply.
REPORTERS: tuple[str, ...] = (
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.1-sol",
    "google/gemini-4-argon",
    "x-ai/grok-4.7",
    "deepseek/deepseek-v4.1-flash",
    "anthropic/claude-haiku-5.5",
)

# Per-model request overrides, set from the 19 Nov 2026 smoke test before any study data:
# at provider defaults these models either used ~12,700 reasoning tokens per call (Grok)
# or spent the whole max_tokens budget reasoning and returned no text (DeepSeek).
MODEL_PARAMS: dict[str, dict] = {
    "x-ai/grok-4.7": {"reasoning": {"effort": "low"}},
    "deepseek/deepseek-v4.1-flash": {"reasoning": {"enabled": False}},
}


def params_for(model: str, base: dict) -> dict:
    return {**base, **MODEL_PARAMS.get(model, {})}

STUDY_B_MODELS: tuple[str, ...] = (
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.1-sol",
    "google/gemini-4-argon",
)

# Study C (amendment, 19 Nov 2026): (smaller, larger) pairs. Haiku vs Opus mirrors Project Deal.
STUDY_C_PAIRINGS: tuple[tuple[str, str], ...] = (
    ("anthropic/claude-haiku-5.5", "anthropic/claude-opus-5.5"),
    ("anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5"),
    ("deepseek/deepseek-v4.1-flash", "openai/gpt-6.1-sol"),
)

# Study D (amendment, 19 Nov 2026; prereg section 8).
OPUS = "anthropic/claude-opus-5.5"
STUDY_D_SCRIPT_MODELS: tuple[str, ...] = (*REPORTERS, OPUS)
STUDY_D_SCRIPT_PAIRS = 25   # x 2 roles x 2 scripts per model
STUDY_D_TOUGH: tuple[str, str] = ("anthropic/claude-haiku-5.5", "deepseek/deepseek-v4.1-flash")
STUDY_D_TOUGH_PAIRS = 50    # the Study B pairs
STUDY_D_BACKBONE: tuple[str, str] = ("anthropic/claude-haiku-5.5", "anthropic/claude-sonnet-5.5")
STUDY_D_BACKBONE_PAIRS = 40  # x 2 roles x 2 arms
