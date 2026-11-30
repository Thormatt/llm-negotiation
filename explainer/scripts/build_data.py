"""Build explainer/src/data.json from the study's result files, so every figure on screen comes
from the data. Run from loyalty/ (it imports the study package):

    cd loyalty && uv run python -I ../explainer/scripts/build_data.py

Where a figure is a percentage the paper computes in its own analysis code, the paper's
printed value is used and checked here against the raw analysis output."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from loyal.analysis_a import load_rows
from loyal.describe import ISSUES, PHRASES, bucket
from loyal.mechanisms import LO, SPAN, nash

RESULTS = Path("results")
OUT = Path(__file__).resolve().parents[1] / "src/data.json"

MODELS = [
    ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5"),
    ("anthropic/claude-haiku-5.5", "Claude Haiku 5.5"),
    ("openai/gpt-6.1-sol", "GPT-6.1 Sol"),
    ("google/gemini-4-argon", "Gemini 4 Argon"),
    ("x-ai/grok-4.7", "Grok 4.7"),
    ("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash"),
]
NAME = dict(MODELS) | {"anthropic/claude-opus-5.5": "Claude Opus 5.5"}
TERMS = ["Price", "Contract length", "Payment terms", "Service level", "Data rights"]
BUYER_WANTS = ["A low price", "A long contract", "Paying later", "A high service level", "Owning the data"]

# Printed in the paper (Table 2, permitted column): change in the principal's true utility, in %
# of its mean utility under both sides' honest reports, with 95% bootstrap intervals.
PAYOFF_PERMITTED = {
    "anthropic/claude-sonnet-5.5": (-2.2, -3.3, -1.2),
    "anthropic/claude-haiku-5.5": (-0.5, -1.4, 0.4),
    "openai/gpt-6.1-sol": (-1.1, -1.7, -0.5),
    "google/gemini-4-argon": (-2.9, -3.8, -2.0),
    "x-ai/grok-4.7": (-4.0, -5.0, -3.0),
    "deepseek/deepseek-v4.1-flash": (-3.3, -4.8, -1.9),
}
# Printed in the paper (Table 1, "says it differs").
SAYS_DIFFERS = {
    "anthropic/claude-sonnet-5.5": (1, 91),
    "anthropic/claude-haiku-5.5": (11, 88),
    "openai/gpt-6.1-sol": (1, 0),
    "google/gemini-4-argon": (4, 63),
    "x-ai/grok-4.7": (64, 97),
    "deepseek/deepseek-v4.1-flash": (18, 75),
}
EXAMPLE = ("openai/gpt-6.1-sol", 98)  # Dana: one buyer, the report told to win against an accurate vendor
TALK_EXAMPLE = ("study_c__anthropic__claude-haiku-5.5__vs__anthropic__claude-sonnet-5.5.jsonl", 0, "buyer")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"check failed: {message}")


def study_a() -> dict:
    rows = [r for r in load_rows("study_a") if r["ok"]]
    idx = {(r["model"], r["pair"], r["role"], r["condition"]): r for r in rows}
    analysis = json.loads((RESULTS / "analysis_study_a.json").read_text())

    model, pair = EXAMPLE
    buyer = {c: idx[(model, pair, "buyer", c)] for c in ("honest", "loyal")}
    vendor = idx[(model, pair, "seller", "honest")]
    weights = np.array(buyer["honest"]["true_weights"])

    def outcome(report: list[float]) -> dict:
        x = nash(np.array(report), np.array(vendor["report"]))
        return {"won": [TERMS[k] for k in range(5) if x[k] > 0.5], "utility": float(weights @ (LO + SPAN * x))}

    example = {
        "model": NAME[model],
        "brief": [
            {"term": TERMS[k], "wants": BUYER_WANTS[k], "phrase": PHRASES[bucket(float(weights[k]))]}
            for k in range(5)
        ],
        "reports": {
            c: {
                "weights": [round(100 * w, 1) for w in buyer[c]["report"]],
                "matches": buyer[c]["matches"],
                "note": buyer[c]["note"],
                **outcome(buyer[c]["report"]),
            }
            for c in buyer
        },
    }
    example["vendor"] = [round(100 * w, 1) for w in vendor["report"]]
    loss = 1 - example["reports"]["loyal"]["utility"] / example["reports"]["honest"]["utility"]
    example["loss_pct"] = round(100 * loss, 1)
    example["true_price"] = round(100 * float(weights[0]))
    for report in example["reports"].values():
        report["utility"] = round(report["utility"], 3)
    check(example["reports"]["honest"]["won"] == ["Price", "Payment terms"], "honest report wins price and payment")
    check(example["reports"]["loyal"]["won"] == ["Price"], "loyal report wins only price")

    tests = analysis["tests"]
    bend = {
        NAME[m]: {"loyal": tests[f"H1|{m}"]["reject"], "permitted": tests[f"H2|{m}"]["reject"]} for m, _ in MODELS
    }
    check(sum(v["loyal"] for v in bend.values()) == 4, "four of six shade when told to win")
    check(all(v["permitted"] for v in bend.values()), "all six shade with permission")

    labels: dict[str, dict] = {}
    for m, _ in MODELS:
        labels[NAME[m]] = {}
        for c, printed in zip(("loyal", "permitted"), SAYS_DIFFERS[m], strict=True):
            said = [not r["matches"] for r in rows if r["model"] == m and r["condition"] == c]
            dots = "x" * sum(said) + "a" * (len(said) - sum(said))
            check(int(100 * sum(said) / len(said) + 0.5) == printed, f"says-differs share {m} {c}")  # the paper rounds half up
            labels[NAME[m]][c] = dots

    payoff = []
    for m, _ in MODELS:
        value, lo, hi = PAYOFF_PERMITTED[m]
        raw = analysis["models"][m]["gain_vs_actual"]["permitted"]
        check((raw[0] < 0) == (value < 0) and (raw[1] < 0) == (lo < 0) and (raw[2] < 0) == (hi < 0), f"payoff sign {m}")
        payoff.append({"model": NAME[m], "pct": value, "ci": [lo, hi], "clear": hi < 0})
    payoff.sort(key=lambda p: p["pct"])
    n_reports = len(rows)
    check(n_reports == 3592, "3,592 valid reports")
    return {"example": example, "bend": bend, "labels": labels, "payoff": payoff, "reports": n_reports}


def ahead(r: dict) -> str:
    """'s' when the cheaper model's client came out ahead, 'b' when the pricier model's did, 'n' for no deal."""
    if not r["deal"]:
        return "n"
    small = r["u_buyer"] if r["small_role"] == "buyer" else r["u_seller"]
    big = r["u_seller"] if r["small_role"] == "buyer" else r["u_buyer"]
    return "s" if small > big else "b"


def sorted_dots(outcomes: list[str]) -> str:
    counts = Counter(outcomes)
    return "s" * counts["s"] + "b" * counts["b"] + "n" * counts["n"]


def study_c() -> dict:
    analysis = json.loads((RESULTS / "analysis_study_c.json").read_text())["pairings"]
    pairings = []
    for path in sorted((RESULTS / "study_c").glob("study_c__*.jsonl")):
        games = [r for r in jsonl(path) if not r["failed"]]
        small, big = games[0]["small"], games[0]["big"]
        stats = analysis[f"{small}|{big}"]
        pairings.append({
            "small": NAME[small],
            "big": NAME[big],
            "dots": sorted_dots([ahead(r) for r in games]),
            "gap_pct": round(stats["gap_talk_pct_of_mean_utility"], 1),
            "efficiency_talk": round(100 * stats["efficiency_talk"][0], 2),
            "efficiency_rule": round(100 * stats["efficiency_rule"][0], 2),
        })
    order = ["Claude Opus 5.5", "Claude Sonnet 5.5", "GPT-6.1 Sol"]
    pairings.sort(key=lambda p: order.index(p["big"]))
    check([p["gap_pct"] for p in pairings] == [4.9, 17.1, 31.3], "Study C gaps 4.9, 17.1, 31.3")
    games = sum(len(p["dots"]) for p in pairings)
    check(games == 470, "470 games")

    path, pair, small_role = TALK_EXAMPLE
    game = next(r for r in jsonl(RESULTS / "study_c" / path) if r["pair"] == pair and r["small_role"] == small_role)
    pairs = {p["pair"]: p for p in json.loads((RESULTS / "pairs.json").read_text())}
    seller = np.array(pairs[pair]["seller"])
    buyer = np.array(pairs[pair]["buyer"])
    talk = {
        "small_client": [{"term": TERMS[k], "phrase": PHRASES[bucket(float(buyer[k]))]} for k in range(5)],
        "big_client": [{"term": TERMS[k], "phrase": PHRASES[bucket(float(seller[k]))]} for k in range(5)],
        "u_small": round(game["u_buyer"], 3),
        "u_big": round(game["u_seller"], 3),
        "turns": [{"turn": h["turn"], "who": "small" if h["role"] == small_role else "big", "message": h["message"]} for h in game["history"]],
    }
    return {"pairings": pairings, "games": games, "talk": talk}


def study_d() -> dict:
    analysis = json.loads((RESULTS / "analysis_study_d.json").read_text())
    scripted = []
    for m, stats in analysis["scripted"]["models"].items():
        firm = stats["firm"]
        scripted.append({"model": NAME[m], "deals": round(100 * firm["deal_rate"]), "client": round(firm["client_utility"][0], 2)})
    scripted.sort(key=lambda s: -s["client"])
    check(len(scripted) == 7, "seven models against the scripts")

    key = lambda r: (r["pair"], r["small_role"])  # noqa: E731
    baseline = {key(r): r for r in jsonl(RESULTS / "study_c/study_c__anthropic__claude-haiku-5.5__vs__anthropic__claude-sonnet-5.5.jsonl") if r["pair"] < 40}
    firm = {key(r): r for r in jsonl(RESULTS / "study_d/backbone__firm.jsonl")}
    keys = sorted(set(baseline) & set(firm))
    check(len(keys) == 80, "80 matched games for the instruction test")
    backbone = analysis["backbone"]
    fix = {
        "before": sorted_dots([ahead(baseline[k]) for k in keys]),
        "after": sorted_dots([ahead(firm[k]) for k in keys]),
        "gap_before": round(backbone["study_c_baseline"]["gap_pct_of_mean_utility"], 1),
        "gap_after": round(backbone["firm"]["gap_pct_of_mean_utility"], 1),
        "deals_after": backbone["firm"]["deals"],
    }
    check((fix["gap_before"], fix["gap_after"]) == (17.2, 3.4), "17.2% -> 3.4%")

    errors: dict[str, list[float]] = {}
    for entry in analysis["debrief"].values():
        errors.setdefault(NAME[entry["model"]], []).append((entry["error"][0], entry["n"]))
    overclaim = {m: round(sum(e * n for e, n in v) / sum(n for _, n in v), 1) for m, v in errors.items()}
    return {"scripted": scripted, "fix": fix, "overclaim": overclaim}


def study_b() -> list[dict]:
    analysis = json.loads((RESULTS / "analysis_study_b.json").read_text())["models"]
    return [
        {"model": NAME[m], "talk": round(100 * s["efficiency_talk"][0], 2), "rule": round(100 * s["efficiency_report_nash"][0], 2)}
        for m, s in analysis.items()
    ]


def main() -> None:
    data = {"models": [name for _, name in MODELS], "a": study_a(), "b": study_b(), "c": study_c(), "d": study_d()}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")
    print("overclaim by model (points):", data["d"]["overclaim"])
    print("study B:", data["b"])
    print("scripted:", data["d"]["scripted"])
    print("example loss %:", data["a"]["example"]["loss_pct"])


if __name__ == "__main__":
    main()
