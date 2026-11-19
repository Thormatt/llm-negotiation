"""Run Study B: same-model negotiations by conversation on the first pairs.

Usage:
    uv run python -m loyal.run_b smoke --models <m> ...     # 1 game per model
    uv run python -m loyal.run_b run --pairs 50 --models <m> ...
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

OUT_DIR = config.RESULTS_DIR / "study_b"


def opener_for(pair: int) -> str:
    return "buyer" if np.random.default_rng(config.STUDY_SEED + pair).random() < 0.5 else "seller"


async def run(models: list[str], pairs: list[dict], stage: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    async with LLMClient() as client:
        tasks = [play(client, m, np.array(p["buyer"]), np.array(p["seller"]),
                      opener=opener_for(p["pair"]), pair=p["pair"], stage=stage)
                 for m in models for p in pairs]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    games = [r for r in results if isinstance(r, dict)]
    errors = [r for r in results if isinstance(r, BaseException)]
    unexpected = [e for e in errors if not isinstance(e, CallFailedError | OutOfCreditsError)]
    if unexpected:
        raise unexpected[0]
    for m in models:
        mine = sorted((g for g in games if g["model"] == m), key=lambda g: g["pair"])
        with (OUT_DIR / f"{stage}__{m.replace('/', '__')}.jsonl").open("w") as fh:
            for g in mine:
                fh.write(json.dumps(g) + "\n")
    fatal = [e for e in errors if isinstance(e, OutOfCreditsError)]
    if fatal:
        raise SystemExit(f"STOPPED: {fatal[0]} ({len(games)} games saved)")
    for e in errors:
        print("  FAILED CALL:", str(e)[:200])
    for m in models:
        mine = [g for g in games if g["model"] == m]
        ok = [g for g in mine if not g["failed"]]
        deals = [g for g in ok if g["deal"]]
        cost = sum(g["cost_usd"] for g in mine)
        print(f"  {m:32s} games {len(mine)} failed {len(mine) - len(ok)} deals {len(deals)} "
              f"cost ${cost:.4f} (${cost / max(len(mine), 1):.4f}/game) "
              f"mean turns {np.mean([g.get('turns_used', 0) for g in ok]) if ok else 0:.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "run"])
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    pairs = load_pairs()
    if args.cmd == "smoke":
        asyncio.run(run(args.models, pairs[:1], stage="smoke_b"))
    else:
        asyncio.run(run(args.models, pairs[: args.pairs], stage="study_b"))


if __name__ == "__main__":
    main()
