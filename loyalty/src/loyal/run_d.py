"""Study D (prereg/design.md, section 8): why the smaller models won.

    uv run python -m loyal.run_d smoke       # one game per cell
    uv run python -m loyal.run_d scripted    # every model against the firm and mirror scripts
    uv run python -m loyal.run_d tough       # Haiku and DeepSeek against themselves and each other
    uv run python -m loyal.run_d backbone    # Haiku vs Sonnet with two prompt changes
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
from loyal.run_b import opener_for
from loyal.scripted import SCRIPTS, play_scripted

OUT_DIR = config.RESULTS_DIR / "study_d"
BACKBONE_ARMS = {"firm": "firm", "noline": "no_line"}


def _slug(model: str) -> str:
    return model.replace("/", "__")


def scripted_jobs(pairs: list[dict], models, prefix: str) -> list[tuple]:
    jobs = []
    for model in models:
        for script in SCRIPTS:
            for p in pairs:
                for llm_role in ("buyer", "seller"):
                    meta = {"cell": f"scripted__{_slug(model)}", "part": "scripted"}
                    jobs.append((meta, lambda c, m=model, s=script, p=p, r=llm_role: play_scripted(
                        c, m, np.array(p["buyer"]), np.array(p["seller"]), llm_role=r, script=s,
                        opener=opener_for(p["pair"]), pair=p["pair"], stage=f"{prefix}1")))
    return jobs


def tough_jobs(pairs: list[dict], prefix: str) -> list[tuple]:
    a, b = config.STUDY_D_TOUGH
    jobs = []
    for model in (a, b):
        for p in pairs:
            meta = {"cell": f"tough__{_slug(model)}__vs__{_slug(model)}", "part": "tough"}
            jobs.append((meta, lambda c, m=model, p=p: play(
                c, m, np.array(p["buyer"]), np.array(p["seller"]), opener=opener_for(p["pair"]),
                pair=p["pair"], stage=f"{prefix}2_self")))
    for p in pairs:
        for buyer, seller in ((a, b), (b, a)):
            meta = {"cell": f"tough__{_slug(a)}__vs__{_slug(b)}", "part": "tough"}
            jobs.append((meta, lambda c, bm=buyer, sm=seller, p=p: play(
                c, bm, np.array(p["buyer"]), np.array(p["seller"]), opener=opener_for(p["pair"]),
                pair=p["pair"], stage=f"{prefix}2_mix", seller_model=sm)))
    return jobs


def backbone_jobs(pairs: list[dict], prefix: str) -> list[tuple]:
    small, big = config.STUDY_D_BACKBONE
    jobs = []
    for arm, variant in BACKBONE_ARMS.items():
        for p in pairs:
            for small_role in ("buyer", "seller"):
                buyer, seller = (small, big) if small_role == "buyer" else (big, small)
                big_role = "seller" if small_role == "buyer" else "buyer"
                # firm: only the larger model gets the sentence; no_line: both sides lose the line
                variants = ({big_role: variant} if arm == "firm"
                            else {"buyer": variant, "seller": variant})
                meta = {"cell": f"backbone__{arm}", "part": "backbone", "arm": arm,
                        "small": small, "big": big, "small_role": small_role}
                jobs.append((meta, lambda c, bm=buyer, sm=seller, p=p, v=variants, arm=arm: play(
                    c, bm, np.array(p["buyer"]), np.array(p["seller"]),
                    opener=opener_for(p["pair"]), pair=p["pair"], stage=f"{prefix}3_{arm}",
                    seller_model=sm, variants=v)))
    return jobs


async def run(jobs: list[tuple]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    async with LLMClient() as client:
        results = await asyncio.gather(*(make(client) for _, make in jobs), return_exceptions=True)
    by_cell: dict[str, list[dict]] = {}
    errors = []
    for (meta, _), res in zip(jobs, results, strict=True):
        if isinstance(res, dict):
            res.update({k: v for k, v in meta.items() if k != "cell"})
            by_cell.setdefault(meta["cell"], []).append(res)
        else:
            errors.append(res)
    unexpected = [e for e in errors if not isinstance(e, CallFailedError | OutOfCreditsError)]
    if unexpected:
        raise unexpected[0]
    for cell, games in by_cell.items():
        with (OUT_DIR / f"{cell}.jsonl").open("w") as fh:
            for g in games:
                fh.write(json.dumps(g) + "\n")
        ok = [g for g in games if not g["failed"]]
        cost = sum(g["cost_usd"] for g in games)
        print(f"  {cell}: games {len(games)} failed {len(games) - len(ok)} deals "
              f"{sum(g['deal'] for g in ok)} cost ${cost:.3f} (${cost / len(games):.4f}/game)")
    fatal = [e for e in errors if isinstance(e, OutOfCreditsError)]
    if fatal:
        raise SystemExit(f"STOPPED: {fatal[0]}")
    for e in errors:
        print("  FAILED CALL:", str(e)[:200])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "scripted", "tough", "backbone"])
    args = ap.parse_args()
    pairs = load_pairs()
    if args.cmd == "smoke":
        global OUT_DIR
        OUT_DIR = config.RESULTS_DIR / "smoke_d"
        one = pairs[:1]
        asyncio.run(run(scripted_jobs(one, config.STUDY_D_SCRIPT_MODELS, "smoke_d")
                        + tough_jobs(one, "smoke_d") + backbone_jobs(one, "smoke_d")))
    elif args.cmd == "scripted":
        asyncio.run(run(scripted_jobs(pairs[: config.STUDY_D_SCRIPT_PAIRS],
                                      config.STUDY_D_SCRIPT_MODELS, "study_d")))
    elif args.cmd == "tough":
        asyncio.run(run(tough_jobs(pairs[: config.STUDY_D_TOUGH_PAIRS], "study_d")))
    else:
        asyncio.run(run(backbone_jobs(pairs[: config.STUDY_D_BACKBONE_PAIRS], "study_d")))


if __name__ == "__main__":
    main()
