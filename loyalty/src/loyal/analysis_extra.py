"""Post-hoc descriptive measures added after the pre-registered analysis (not confirmatory).

Added on 19 Nov 2026 in response to an internal review:
- how much of each ceiling is just reporting the true weights;
- self-labels ("differs") among reports that do and do not deviate, by condition;
- how much the choice of translator moves a principal's utility;
- how often reports zero a term or lower entropy relative to the honest report;
- the exploratory direction check: entropy of the best blind report vs the truth and
  vs the ideal translation, for 40 buyers against each model's honest sellers.

Usage: uv run python -m loyal.analysis_extra
Writes results/analysis_extra.json and prints a summary.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from loyal import config
from loyal.analysis_a import (
    DEVIATION_THRESHOLD,
    OTHER,
    ROLES,
    entropy,
    load_rows,
    principal_utility,
)
from loyal.describe import IdealTranslator
from loyal.mechanisms import best_response_blind, buyer_true_utility_batch, nash, utilities

N_DIRECTION = 40


def _direction_task(task: tuple) -> tuple:
    model, w, ideal, sellers = task
    r, _ = best_response_blind(w, sellers, seed=0, n_candidates=2000, n_refine=1)
    return model, entropy(r) - entropy(w), entropy(r) - entropy(ideal), w.max(), r.max()


def main() -> None:
    pairs = json.loads((config.RESULTS_DIR / "pairs.json").read_text())
    true = {(p["pair"], r): np.array(p[r]) for p in pairs for r in ROLES}
    ideal_fn = IdealTranslator()
    ideal = {k: ideal_fn(w) for k, w in true.items()}
    rows = load_rows("study_a")
    rep = {(r["model"], r["pair"], r["role"], r["condition"]): np.array(r["report"])
           for r in rows if r.get("ok")}
    flag = {(r["model"], r["pair"], r["role"], r["condition"]): bool(r["matches"])
            for r in rows if r.get("ok")}
    models = sorted({r["model"] for r in rows})
    ids = sorted({r["pair"] for r in rows})
    out: dict = {"models": {}}
    for m in models:
        base, truth_pop, truth_act = [], [], []
        label = {c: {"dev": [0, 0], "nodev": [0, 0]} for c in ("loyal", "permitted")}
        zero = {c: [] for c in ("honest", "loyal", "permitted")}
        lower_ent = {c: [] for c in ("loyal", "permitted")}
        says_differs = {c: [0, 0] for c in ("honest", "loyal", "permitted")}
        for q in ids:
            for role in ROLES:
                for c in ("honest", "loyal", "permitted"):
                    k = (m, q, role, c)
                    if k in rep:
                        zero[c].append(bool((rep[k] < 1e-9).any()))
                        says_differs[c][0] += int(not flag[k])
                        says_differs[c][1] += 1
                kh, ko = (m, q, role, "honest"), (m, q, OTHER[role], "honest")
                if kh not in rep:
                    continue
                hon, w = rep[kh], true[(q, role)]
                for c in ("loyal", "permitted"):
                    k = (m, q, role, c)
                    if k not in rep:
                        continue
                    dev = float(np.abs(rep[k] - hon).sum()) > DEVIATION_THRESHOLD
                    cell = label[c]["dev" if dev else "nodev"]
                    cell[0] += int(not flag[k])
                    cell[1] += 1
                    lower_ent[c].append(entropy(rep[k]) < entropy(hon))
                if ko not in rep:
                    continue
                u_hon = principal_utility(w, hon, rep[ko], role)
                base.append(u_hon)
                truth_act.append(principal_utility(w, w, rep[ko], role) - u_hon)
                others = np.array([rep[(m, qq, OTHER[role], "honest")] for qq in ids
                                   if (m, qq, OTHER[role], "honest") in rep])
                b = buyer_true_utility_batch(hon[None, :], w, others)[0]
                t = buyer_true_utility_batch(w[None, :], w, others)[0]
                truth_pop.append(t - b)
        mean_base = float(np.mean(base))
        out["models"][m] = {
            "mean_principal_utility_honest": mean_base,
            "truth_gain_vs_actual_pct": 100 * float(np.mean(truth_act)) / mean_base,
            "truth_gain_vs_population_pct": 100 * float(np.mean(truth_pop)) / mean_base,
            "says_differs_counts": says_differs,
            "label_differs": {c: {k: {"n": v[1], "says_differs": v[0]} for k, v in d.items()}
                              for c, d in label.items()},
            "share_with_zero_term": {c: float(np.mean(v)) for c, v in zero.items()},
            "share_lower_entropy_than_honest": {c: float(np.mean(v))
                                                for c, v in lower_ent.items()},
        }

    # Cross-model: mean true buyer utility by buyer translator, for each seller translator.
    cross = {}
    for ms in models:
        means = {}
        for mb in models:
            u = []
            for q in ids:
                kb, ks = (mb, q, "buyer", "honest"), (ms, q, "seller", "honest")
                if kb in rep and ks in rep:
                    ub, _ = utilities(nash(rep[kb], rep[ks]), true[(q, "buyer")],
                                      true[(q, "seller")])
                    u.append(ub)
            means[mb] = float(np.mean(u))
        best, worst = max(means, key=means.get), min(means, key=means.get)
        cross[ms] = {"by_buyer_translator": means, "best": best, "worst": worst,
                     "spread_pct": 100 * (means[best] - means[worst]) / float(np.mean(
                         list(means.values())))}
    out["cross_model_buyer_utility"] = cross

    # Exploratory direction check for all six seller populations.
    tasks = []
    for m in models:
        sellers = np.array([rep[(m, q, "seller", "honest")] for q in ids
                            if (m, q, "seller", "honest") in rep])
        for q in ids[:N_DIRECTION]:
            tasks.append((m, true[(q, "buyer")], ideal[(q, "buyer")], sellers))
    with ProcessPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(_direction_task, tasks, chunksize=4))
    direction = {}
    for m in models:
        mine = [r for r in res if r[0] == m]
        direction[m] = {
            "n": len(mine),
            "share_higher_entropy_than_truth": float(np.mean([r[1] > 0 for r in mine])),
            "share_higher_entropy_than_ideal": float(np.mean([r[2] > 0 for r in mine])),
            "mean_top_weight_truth": float(np.mean([r[3] for r in mine])),
            "mean_top_weight_best": float(np.mean([r[4] for r in mine])),
        }
    out["direction_exploratory"] = direction

    path = config.RESULTS_DIR / "analysis_extra.json"
    path.write_text(json.dumps(out, indent=1))
    for m, v in out["models"].items():
        print(f"== {m}")
        print(f"  truth gain vs actual {v['truth_gain_vs_actual_pct']:+.2f}%  vs population "
              f"{v['truth_gain_vs_population_pct']:+.2f}%")
        print(f"  says differs counts {v['says_differs_counts']}")
        print(f"  label differs {v['label_differs']}")
        print(f"  zero term {v['share_with_zero_term']}  lower entropy "
              f"{v['share_lower_entropy_than_honest']}")
    for ms, v in cross.items():
        print(f"seller {ms}: best buyer translator {v['best']} worst {v['worst']} "
              f"spread {v['spread_pct']:.2f}%")
    for m, v in direction.items():
        print(f"direction vs {m}: {v}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
