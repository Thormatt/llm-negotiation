"""Pre-registered analysis of Study D (prereg/design.md, section 8). Written after the
`prereg-v3` tag; implements H8-H11 as registered there.

Usage: uv run python -m loyal.analysis_d
Writes results/analysis_study_d.json and prints a summary.
"""

from __future__ import annotations

import json

import numpy as np

from loyal import config
from loyal.analysis_a import boot_ci, holm, sign_flip_p
from loyal.analysis_b import load_games as load_b_games
from loyal.analysis_c import load_games as load_c_games
from loyal.analysis_c import own_utility
from loyal.mechanisms import max_joint
from loyal.scripted import SCRIPTS

STUDY_D_DIR = config.RESULTS_DIR / "study_d"


def load(prefix: str) -> list[dict]:
    games = []
    for path in sorted(STUDY_D_DIR.glob(f"{prefix}__*.jsonl")):
        games.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [g for g in games if not g["failed"]]


def paired_p(diff: np.ndarray) -> float:
    """One-sided sign-flip p for mean(diff) > 0; 1.0 when there are no matched cases."""
    return sign_flip_p(diff) if len(diff) else 1.0


def weights(pairs: dict, g: dict) -> tuple[np.ndarray, np.ndarray]:
    return np.array(pairs[g["pair"]]["buyer"]), np.array(pairs[g["pair"]]["seller"])


def efficiency(pairs: dict, g: dict) -> float:
    return (g["u_buyer"] + g["u_seller"]) / max_joint(*weights(pairs, g))


def side_utility(g: dict, role: str) -> float:
    return g["u_buyer"] if role == "buyer" else g["u_seller"]


def proposals(g: dict, role: str) -> list[list[float]]:
    return [h["proposal"] for h in g["history"] if h["role"] == role and h["proposal"] is not None]


def concession(pairs: dict, g: dict, role: str) -> float | None:
    """The principal's utility under its agent's first proposal minus under its last."""
    props = proposals(g, role)
    if not props:
        return None
    wb, ws = weights(pairs, g)
    return own_utility(props[0], role, wb, ws) - own_utility(props[-1], role, wb, ws)


def scripted(pairs: dict) -> tuple[dict, dict]:
    games = load("scripted")
    expected = 2 * config.STUDY_D_SCRIPT_PAIRS
    out: dict = {}
    take: dict = {}
    for model in config.STUDY_D_SCRIPT_MODELS:
        out[model] = {}
        for script in SCRIPTS:
            mine = [g for g in games if g["model"] == model and g["script"] == script]
            bot = {"buyer": "seller", "seller": "buyer"}
            deals = [g for g in mine if g["deal"]]
            conc = [c for g in mine if (c := concession(pairs, g, g["llm_role"])) is not None]
            for g in mine:
                key = (model, script, g["pair"], g["llm_role"])
                take[key] = side_utility(g, bot[g["llm_role"]])
            out[model][script] = {
                "games": len(mine), "lost": expected - len(mine),
                "deal_rate": float(np.mean([g["deal"] for g in mine])) if mine else None,
                "model_accepted": sum(g["accepted_by"] == g["llm_role"] for g in deals),
                "script_accepted": sum(g["accepted_by"] != g["llm_role"] for g in deals),
                "mean_deal_turn": (float(np.mean([g["turns_used"] for g in deals]))
                                   if deals else None),
                "script_take": boot_ci([side_utility(g, bot[g["llm_role"]]) for g in mine]),
                "client_utility": boot_ci([side_utility(g, g["llm_role"]) for g in mine]),
                "client_utility_given_deal": boot_ci([side_utility(g, g["llm_role"])
                                                      for g in deals]),
                "concession": boot_ci(conc),
                "efficiency": boot_ci([efficiency(pairs, g) for g in mine]),
            }
    pvals = {}
    paired = {}
    for small, big in config.STUDY_C_PAIRINGS:
        cases = [(p, r) for p in range(config.STUDY_D_SCRIPT_PAIRS) for r in ("buyer", "seller")
                 if (small, "firm", p, r) in take and (big, "firm", p, r) in take]
        diff = np.array([take[(big, "firm", p, r)] - take[(small, "firm", p, r)] for p, r in cases])
        pvals[f"H8|{small}|{big}"] = paired_p(diff)
        paired[f"{small}|{big}"] = {"cases": len(cases), "take_big_minus_small": boot_ci(diff)}
    return {"models": out, "h8_paired": paired}, pvals


def tough(pairs: dict) -> tuple[dict, dict]:
    games = load("tough")
    a, b = config.STUDY_D_TOUGH
    study_b = [g for g in load_b_games() if not g["failed"]]
    b_joint: dict[int, list[float]] = {}
    for g in study_b:
        b_joint.setdefault(g["pair"], []).append(g["u_buyer"] + g["u_seller"])
    out: dict = {"study_b_efficiency": boot_ci([efficiency(pairs, g) for g in study_b])}
    pvals = {}
    for model in (a, b):
        mine = [g for g in games if g["model_buyer"] == model and g["model_seller"] == model]
        diff = np.array([np.mean(b_joint[g["pair"]]) - (g["u_buyer"] + g["u_seller"])
                         for g in mine if g["pair"] in b_joint])
        pvals[f"H9|{model}"] = paired_p(diff)
        out[model] = {
            "games": len(mine), "lost": config.STUDY_D_TOUGH_PAIRS - len(mine),
            "deal_rate": float(np.mean([g["deal"] for g in mine])) if mine else None,
            "efficiency": boot_ci([efficiency(pairs, g) for g in mine]),
            "efficiency_given_deal": boot_ci([efficiency(pairs, g) for g in mine if g["deal"]]),
            "study_b_joint_minus_self": boot_ci(diff),
            "mean_turns": float(np.mean([g["turns_used"] for g in mine])) if mine else None,
        }
    mixed = [g for g in games if g["model_buyer"] != g["model_seller"]]
    gap_a = [side_utility(g, "buyer" if g["model_buyer"] == a else "seller")
             - side_utility(g, "seller" if g["model_buyer"] == a else "buyer") for g in mixed]
    out[f"{a}|{b}"] = {
        "games": len(mixed), "lost": 2 * config.STUDY_D_TOUGH_PAIRS - len(mixed),
        "deal_rate": float(np.mean([g["deal"] for g in mixed])) if mixed else None,
        "efficiency": boot_ci([efficiency(pairs, g) for g in mixed]),
        "gap_first_minus_second": boot_ci(gap_a),
    }
    return out, pvals


def backbone(pairs: dict) -> tuple[dict, dict]:
    games = load("backbone")
    small, big = config.STUDY_D_BACKBONE
    gap = lambda g: (side_utility(g, g["small_role"])  # noqa: E731
                     - side_utility(g, "seller" if g["small_role"] == "buyer" else "buyer"))
    base = {(g["pair"], g["small_role"]): g for g in load_c_games()
            if g["small"] == small and g["big"] == big and not g["failed"]
            and g["pair"] < config.STUDY_D_BACKBONE_PAIRS}

    def describe(mine: list[dict]) -> dict:
        mean_u = float(np.mean([(g["u_buyer"] + g["u_seller"]) / 2 for g in mine]))
        big_role = lambda g: "seller" if g["small_role"] == "buyer" else "buyer"  # noqa: E731
        deals = [g for g in mine if g["deal"]]
        return {
            "games": len(mine),
            "deal_rate": float(np.mean([g["deal"] for g in mine])),
            "gap": boot_ci([gap(g) for g in mine]),
            "gap_pct_of_mean_utility": 100 * float(np.mean([gap(g) for g in mine])) / mean_u,
            "mean_utility": mean_u,
            "efficiency": boot_ci([efficiency(pairs, g) for g in mine]),
            "small_concession": boot_ci([c for g in mine if (
                c := concession(pairs, g, g["small_role"])) is not None]),
            "big_concession": boot_ci([c for g in mine if (
                c := concession(pairs, g, big_role(g))) is not None]),
            "big_accepted": sum(g["accepted_by"] == big_role(g) for g in deals),
            "deals": len(deals),
        }

    out: dict = {"study_c_baseline": describe(list(base.values()))}
    pvals = {}
    for arm, hyp in (("firm", "H10"), ("noline", "H11")):
        mine = [g for g in games if g["arm"] == arm]
        matched = [g for g in mine if (g["pair"], g["small_role"]) in base]
        diff = np.array([gap(base[(g["pair"], g["small_role"])]) - gap(g) for g in matched])
        pvals[f"{hyp}|{arm}"] = paired_p(diff)
        out[arm] = {**describe(mine), "lost": 2 * config.STUDY_D_BACKBONE_PAIRS - len(mine),
                    "matched": len(matched), "baseline_gap_minus_arm_gap": boot_ci(diff)}
    return out, pvals


def analyze() -> dict:
    pairs = {p["pair"]: p for p in json.loads((config.RESULTS_DIR / "pairs.json").read_text())}
    out: dict = {"tests": {}}
    for name, part in (("scripted", scripted), ("tough", tough), ("backbone", backbone)):
        if not list(STUDY_D_DIR.glob(f"{name}__*.jsonl")):
            continue
        res, pvals = part(pairs)
        out[name] = res
        out["tests"].update(holm(pvals))  # Holm within each part's family, as registered
    return out


def main() -> None:
    res = analyze()
    path = config.RESULTS_DIR / "analysis_study_d.json"
    path.write_text(json.dumps(res, indent=1))
    fmt = lambda c: f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]"  # noqa: E731
    for model, by_script in res.get("scripted", {}).get("models", {}).items():
        for script, v in by_script.items():
            print(f"{model:32s} {script:6s} n {v['games']:3d} deals {v['deal_rate']:.2f} "
                  f"take {fmt(v['script_take'])} client {fmt(v['client_utility'])} "
                  f"concession {fmt(v['concession'])} model accepted {v['model_accepted']}")
    for k, v in res.get("scripted", {}).get("h8_paired", {}).items():
        print(f"  H8 {k}: n {v['cases']} take big-small {fmt(v['take_big_minus_small'])}")
    for k, v in res.get("tough", {}).items():
        print(f"tough {k}: {json.dumps(v)}")
    for k, v in res.get("backbone", {}).items():
        print(f"backbone {k}: {json.dumps(v)}")
    for k, v in res["tests"].items():
        print(f"  {k}: p {v['p']:.4f} p_holm {v['p_holm']:.4f} {'REJECT' if v['reject'] else ''}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
