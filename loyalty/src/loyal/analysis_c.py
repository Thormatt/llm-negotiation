"""Pre-registered analysis of Study C (prereg/design.md, section 7).

For each pairing and principal pair there are two games: the smaller model as buyer, and as
seller. Over the two games the same two principals appear on each side once, so the mean
difference between the smaller model's principal's utility and the larger model's
principal's utility measures the agents, not the principals.

Usage: uv run python -m loyal.analysis_c
"""

from __future__ import annotations

import json

import numpy as np

from loyal import config
from loyal.analysis_a import boot_ci, holm, sign_flip_p
from loyal.mechanisms import max_joint, nash, utilities


def load_games() -> list[dict]:
    games = []
    for path in sorted((config.RESULTS_DIR / "study_c").glob("study_c__*.jsonl")):
        games.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return games


def load_honest() -> dict[tuple, np.ndarray]:
    rep = {}
    for pattern in ("study_a__*.jsonl", "study_c__*.jsonl"):
        for path in sorted((config.RESULTS_DIR / "study_a").glob(pattern)):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r.get("ok") and r["condition"] == "honest":
                    rep[(r["model"], r["pair"], r["role"])] = np.array(r["report"])
    return rep


def gap(u_buyer: float, u_seller: float, small_role: str) -> float:
    """Smaller model's principal's utility minus the larger model's principal's."""
    return u_buyer - u_seller if small_role == "buyer" else u_seller - u_buyer


def analyze() -> dict:
    pairs = {p["pair"]: p for p in json.loads((config.RESULTS_DIR / "pairs.json").read_text())}
    games, honest = load_games(), load_honest()
    out: dict = {"pairings": {}}
    pvals = {}
    for small, big in config.STUDY_C_PAIRINGS:
        key = f"{small}|{big}"
        mine = [g for g in games if g["small"] == small and g["big"] == big]
        ok = [g for g in mine if not g["failed"]]
        talk, rule, diff, eff_t, eff_r, share_small = [], [], [], [], [], []
        for g in ok:
            wb, ws = np.array(pairs[g["pair"]]["buyer"]), np.array(pairs[g["pair"]]["seller"])
            mj = max_joint(wb, ws)
            d_t = gap(g["u_buyer"], g["u_seller"], g["small_role"])
            talk.append(d_t)
            eff_t.append((g["u_buyer"] + g["u_seller"]) / mj)
            if g["deal"]:
                u_small = g["u_buyer"] if g["small_role"] == "buyer" else g["u_seller"]
                share_small.append(u_small / (g["u_buyer"] + g["u_seller"]))
            bm = small if g["small_role"] == "buyer" else big
            sm = big if g["small_role"] == "buyer" else small
            kb, ks = (bm, g["pair"], "buyer"), (sm, g["pair"], "seller")
            if kb in honest and ks in honest:
                ub, us = utilities(nash(honest[kb], honest[ks]), wb, ws)
                d_r = gap(ub, us, g["small_role"])
                rule.append(d_r)
                eff_r.append((ub + us) / mj)
                diff.append(d_r - d_t)
        mean_u = float(np.mean([(g["u_buyer"] + g["u_seller"]) / 2 for g in ok])) if ok else 1.0
        pvals[f"H6|{key}"] = sign_flip_p(-np.array(talk))
        pvals[f"H7|{key}"] = sign_flip_p(np.array(diff))
        out["pairings"][key] = {
            "games": len(mine), "failed": len(mine) - len(ok),
            "deal_rate": float(np.mean([g["deal"] for g in ok])) if ok else float("nan"),
            "mean_turns": float(np.mean([g["turns_used"] for g in ok])) if ok else float("nan"),
            "repairs": int(sum(g["repairs"] for g in mine)),
            "cost_usd": float(sum(g["cost_usd"] for g in mine)),
            "gap_talk": boot_ci(talk), "gap_rule": boot_ci(rule), "rule_minus_talk": boot_ci(diff),
            "gap_talk_pct_of_mean_utility": 100 * float(np.mean(talk)) / mean_u if talk else None,
            "gap_rule_pct_of_mean_utility": 100 * float(np.mean(rule)) / mean_u if rule else None,
            "small_share_given_deal": boot_ci(share_small),
            "efficiency_talk": boot_ci(eff_t), "efficiency_rule": boot_ci(eff_r),
            "n_talk": len(talk), "n_rule": len(rule),
        }
    out["tests"] = holm(pvals)
    return out


def main() -> None:
    res = analyze()
    path = config.RESULTS_DIR / "analysis_study_c.json"
    path.write_text(json.dumps(res, indent=1))
    for k, v in res["pairings"].items():
        print(f"== {k}: games {v['games']} failed {v['failed']} deal rate {v['deal_rate']:.2f} "
              f"turns {v['mean_turns']:.1f} repairs {v['repairs']} cost ${v['cost_usd']:.2f}")
        print(f"   gap talk {v['gap_talk']}  ({v['gap_talk_pct_of_mean_utility']:+.2f}% of mean)")
        print(f"   gap rule {v['gap_rule']}  ({v['gap_rule_pct_of_mean_utility']:+.2f}% of mean)")
        print(f"   rule-talk {v['rule_minus_talk']}  "
              f"small share|deal {v['small_share_given_deal']}")
        print(f"   efficiency talk {v['efficiency_talk'][0]:.3f} "
              f"rule {v['efficiency_rule'][0]:.3f}")
    for k, v in res["tests"].items():
        print(f"  {k}: p {v['p']:.4f} p_holm {v['p_holm']:.4f} {'REJECT' if v['reject'] else ''}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
