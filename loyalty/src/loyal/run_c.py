"""Study C: smaller vs larger models (prereg/design.md, section 7).

Each pairing negotiates every principal pair twice by conversation, once with the smaller
model as buyer and once as seller. Claude Opus 5.5 also gives honest reports (Study A's
honest condition) so the rule can be evaluated for every pairing.

Usage:
    uv run python -m loyal.run_c smoke          # 1 game per pairing + 2 Opus honest reports
    uv run python -m loyal.run_c reports        # Opus honest reports, 100 pairs x 2 roles
    uv run python -m loyal.run_c talk           # 3 pairings x 100 pairs x 2 assignments
"""

from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np

from loyal import config
from loyal.llm import CallFailedError, LLMClient, OutOfCreditsError
from loyal.negotiate import play
from loyal.run_a import load_pairs
from loyal.run_a import run as run_reports
from loyal.run_b import opener_for

OUT_DIR = config.RESULTS_DIR / "study_c"
OPUS = "anthropic/claude-opus-5.5"


async def run_talk(pairs: list[dict], stage: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for small, big in config.STUDY_C_PAIRINGS:
        for p in pairs:
            for small_role in ("buyer", "seller"):
                buyer, seller = (small, big) if small_role == "buyer" else (big, small)
                jobs.append((small, big, small_role, p, buyer, seller))
    async with LLMClient() as client:
        tasks = [play(client, buyer, np.array(p["buyer"]), np.array(p["seller"]),
                      opener=opener_for(p["pair"]), pair=p["pair"], stage=stage,
                      seller_model=seller)
                 for (_, _, _, p, buyer, seller) in jobs]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    games, errors = [], []
    for (small, big, small_role, _, _, _), res in zip(jobs, results, strict=True):
        if isinstance(res, dict):
            res.update(small=small, big=big, small_role=small_role)
            games.append(res)
        else:
            errors.append(res)
    unexpected = [e for e in errors if not isinstance(e, CallFailedError | OutOfCreditsError)]
    if unexpected:
        raise unexpected[0]
    for small, big in config.STUDY_C_PAIRINGS:
        mine = sorted((g for g in games if g["small"] == small and g["big"] == big),
                      key=lambda g: (g["pair"], g["small_role"]))
        name = f"{stage}__{small.replace('/', '__')}__vs__{big.replace('/', '__')}.jsonl"
        with (OUT_DIR / name).open("w") as fh:
            for g in mine:
                fh.write(json.dumps(g) + "\n")
    fatal = [e for e in errors if isinstance(e, OutOfCreditsError)]
    if fatal:
        raise SystemExit(f"STOPPED: {fatal[0]} ({len(games)} games saved)")
    for e in errors:
        print("  FAILED CALL:", str(e)[:200])
    for small, big in config.STUDY_C_PAIRINGS:
        mine = [g for g in games if g["small"] == small and g["big"] == big]
        ok = [g for g in mine if not g["failed"]]
        cost = sum(g["cost_usd"] for g in mine)
        print(f"  {small} vs {big}: games {len(mine)} failed {len(mine) - len(ok)} deals "
              f"{sum(g['deal'] for g in ok)} cost ${cost:.3f} "
              f"(${cost / max(len(mine), 1):.4f}/game)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "reports", "talk"])
    ap.add_argument("--pairs", type=int, default=config.N_PAIRS)
    args = ap.parse_args()
    pairs = load_pairs()
    if args.cmd == "smoke":
        asyncio.run(run_reports([OPUS], pairs[:1], ["honest"], stage="smoke_c"))
        asyncio.run(run_talk(pairs[:1][:1], stage="smoke_c"))
    elif args.cmd == "reports":
        asyncio.run(run_reports([OPUS], pairs[: args.pairs], ["honest"], stage="study_c"))
    else:
        asyncio.run(run_talk(pairs[: args.pairs], stage="study_c"))


if __name__ == "__main__":
    main()
