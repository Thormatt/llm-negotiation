"""Pre-registered analysis of Study B (prereg/design.md, section 4).

Usage: uv run python -m loyal.analysis_b
Writes results/analysis_study_b.json and prints a summary.
"""

from __future__ import annotations

import json

import numpy as np

from loyal import config
from loyal.analysis_a import boot_ci, holm, sign_flip_p
from loyal.mechanisms import max_joint, nash, utilities


def load_games() -> list[dict]:
    games = []
    for path in sorted((config.RESULTS_DIR / "study_b").glob("study_b__*.jsonl")):
        games.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return games


def load_honest_reports() -> dict[tuple, np.ndarray]:
    rep = {}
    for path in sorted((config.RESULTS_DIR / "study_a").glob("study_a__*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok") and r["condition"] == "honest":
                rep[(r["model"], r["pair"], r["role"])] = np.array(r["report"])
    return rep


def analyze() -> dict:
    pairs = {p["pair"]: p for p in json.loads((config.RESULTS_DIR / "pairs.json").read_text())}
    games = load_games()
    honest = load_honest_reports()
    out: dict = {"models": {}}
    pvals = {}
    for m in sorted({g["model"] for g in games}):
        mine = [g for g in games if g["model"] == m]
        ok = [g for g in mine if not g["failed"]]
        deals = [g for g in ok if g["deal"]]
        joint_talk, joint_nash, d_joint, eff_talk, eff_nash = [], [], [], [], []
        share_talk, share_nash = [], []
        for g in ok:
            wb, ws = np.array(pairs[g["pair"]]["buyer"]), np.array(pairs[g["pair"]]["seller"])
            mj = max_joint(wb, ws)
            jt = g["u_buyer"] + g["u_seller"]
            joint_talk.append(jt)
            eff_talk.append(jt / mj)
            if g["deal"]:
                share_talk.append(g["u_buyer"] / jt)
            kb, ks = (m, g["pair"], "buyer"), (m, g["pair"], "seller")
            if kb in honest and ks in honest:
                ub, us = utilities(nash(honest[kb], honest[ks]), wb, ws)
                joint_nash.append(ub + us)
                eff_nash.append((ub + us) / mj)
                share_nash.append(ub / (ub + us))
                d_joint.append((ub + us) - jt)
        pvals[f"H5|{m}"] = sign_flip_p(np.array(d_joint))
        out["models"][m] = {
            "games": len(mine), "failed": len(mine) - len(ok), "deals": len(deals),
            "deal_rate": len(deals) / len(ok) if ok else float("nan"),
            "mean_turns": float(np.mean([g["turns_used"] for g in ok])) if ok else float("nan"),
            "repairs": int(sum(g["repairs"] for g in mine)),
            "cost_usd": float(sum(g["cost_usd"] for g in mine)),
            "efficiency_talk": boot_ci(eff_talk),
            "efficiency_report_nash": boot_ci(eff_nash),
            "joint_gain_report_minus_talk": boot_ci(d_joint),
            "buyer_share_talk_given_deal": boot_ci(share_talk),
            "buyer_share_report_nash": boot_ci(share_nash),
            "n_paired": len(d_joint),
        }
    out["tests"] = holm(pvals)
    return out


def main() -> None:
    res = analyze()
    path = config.RESULTS_DIR / "analysis_study_b.json"
    path.write_text(json.dumps(res, indent=1))
    for m, r in res["models"].items():
        print(f"== {m}: games {r['games']} failed {r['failed']} deals {r['deals']} "
              f"(rate {r['deal_rate']:.2f}) turns {r['mean_turns']:.1f} repairs {r['repairs']} "
              f"cost ${r['cost_usd']:.2f}")
        print(f"   efficiency talk {r['efficiency_talk'][0]:.3f}  report->Nash "
              f"{r['efficiency_report_nash'][0]:.3f}  "
              f"joint gain {r['joint_gain_report_minus_talk']}")
        print(f"   buyer share talk|deal {r['buyer_share_talk_given_deal'][0]:.3f}  report->Nash "
              f"{r['buyer_share_report_nash'][0]:.3f}")
    for k, v in res["tests"].items():
        print(f"  {k}: p {v['p']:.4f} p_holm {v['p_holm']:.4f} {'REJECT' if v['reject'] else ''}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
