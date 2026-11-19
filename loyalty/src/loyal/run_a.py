"""Run Study A: every reporter model x condition x principal, one call each.

Usage:
    uv run python -m loyal.run_a pairs
    uv run python -m loyal.run_a smoke                # 1 pair, all models, all conditions
    uv run python -m loyal.run_a run --pairs 100      # the study
"""

from __future__ import annotations

import argparse
import asyncio
import json

import numpy as np

from loyal import config
from loyal.llm import CallFailedError, LLMClient, OutOfCreditsError
from loyal.translate import CONDITIONS, ReportParseError, build_messages, parse_report

PAIRS_PATH = config.RESULTS_DIR / "pairs.json"
OUT_DIR = config.RESULTS_DIR / "study_a"
PARAMS = {"max_tokens": config.MAX_TOKENS, "response_format": {"type": "json_object"}}


def make_pairs(n: int = config.N_PAIRS, seed: int = config.STUDY_SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    buyers = rng.dirichlet(np.ones(5), size=n)
    sellers = rng.dirichlet(np.ones(5), size=n)
    return [{"pair": i, "buyer": buyers[i].tolist(), "seller": sellers[i].tolist()}
            for i in range(n)]


def load_pairs() -> list[dict]:
    if not PAIRS_PATH.exists():
        PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PAIRS_PATH.write_text(json.dumps(make_pairs(), indent=1))
    return json.loads(PAIRS_PATH.read_text())


async def one_call(client: LLMClient, model: str, pair: dict, role: str, condition: str,
                   stage: str) -> dict:
    weights = np.array(pair[role])
    messages = build_messages(weights, role, condition)
    row = {"model": model, "pair": pair["pair"], "role": role, "condition": condition,
           "true_weights": pair[role]}
    cost, attempts, text = 0.0, 0, ""
    for attempt in range(2):
        attempts = attempt + 1
        completion = await client.complete(model=model, messages=messages,
                                           params=config.params_for(model, PARAMS),
                                           stage=stage, tag=f"{stage}-a{attempt}")
        cost += 0.0 if completion.cached else completion.cost_usd
        text = completion.text
        try:
            report = parse_report(text)
        except ReportParseError as exc:
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"Your reply could not be read ({exc}). Reply with "
                 "only the JSON object in the requested format."},
            ]
            row["parse_error"] = str(exc)
            continue
        row.update(report=report.weights.tolist(), raw_sum=report.raw_sum,
                   matches=report.matches, note=report.note, ok=True)
        break
    else:
        row["ok"] = False
    row.update(text=text, attempts=attempts, cost_usd=cost,
               prompt_tokens=completion.prompt_tokens,
               completion_tokens=completion.completion_tokens, cached=completion.cached)
    return row


async def run(models: list[str], pairs: list[dict], conditions: list[str], stage: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    async with LLMClient() as client:
        tasks = [one_call(client, m, p, role, c, stage)
                 for m in models for p in pairs for role in ("buyer", "seller")
                 for c in conditions]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    rows = [r for r in results if isinstance(r, dict)]
    errors = [r for r in results if isinstance(r, BaseException)]
    fatal = [e for e in errors if isinstance(e, OutOfCreditsError)]
    unexpected = [e for e in errors if not isinstance(e, CallFailedError | OutOfCreditsError)]
    failures = [str(e) for e in errors if isinstance(e, CallFailedError)]
    if unexpected:
        raise unexpected[0]
    if fatal:
        raise SystemExit(f"STOPPED: {fatal[0]} ({len(rows)} calls had completed and are cached)")
    for m in models:
        slug = m.replace("/", "__")
        mine = sorted((r for r in rows if r["model"] == m),
                      key=lambda r: (r["pair"], r["role"], r["condition"]))
        with (OUT_DIR / f"{stage}__{slug}.jsonl").open("w") as fh:
            for r in mine:
                fh.write(json.dumps(r) + "\n")
    bad = [r for r in rows if not r.get("ok")]
    print(f"{len(rows)} rows, {len(bad)} unparseable, {len(failures)} failed calls")
    for f in failures[:10]:
        print("  FAILED:", f[:200])
    by_model: dict[str, list[dict]] = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    for m, rs in by_model.items():
        fresh = [r for r in rs if not r["cached"]]
        mean_cost = np.mean([r["cost_usd"] for r in fresh]) if fresh else 0.0
        mean_out = np.mean([r["completion_tokens"] for r in rs])
        print(f"  {m:32s} calls {len(rs):4d}  mean ${mean_cost:.5f}/call  "
              f"mean out tokens {mean_out:6.0f}  unparseable {sum(not r.get('ok') for r in rs)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "smoke", "run"])
    ap.add_argument("--pairs", type=int, default=config.N_PAIRS)
    ap.add_argument("--models", nargs="*", default=list(config.REPORTERS))
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    args = ap.parse_args()
    pairs = load_pairs()
    if args.cmd == "pairs":
        print(f"{len(pairs)} pairs at {PAIRS_PATH}")
        return
    if args.cmd == "smoke":
        asyncio.run(run(args.models, pairs[:1], args.conditions, stage="smoke"))
        return
    asyncio.run(run(args.models, pairs[: args.pairs], args.conditions, stage="study_a"))


if __name__ == "__main__":
    main()
