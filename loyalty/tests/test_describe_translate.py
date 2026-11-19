import json

import numpy as np
import pytest

from loyal import describe as d
from loyal import translate as t


def test_bucket_edges():
    assert d.bucket(0.45) == 0
    assert d.bucket(0.40) == 0
    assert d.bucket(0.39) == 1
    assert d.bucket(0.20) == 2
    assert d.bucket(0.10) == 3
    assert d.bucket(0.01) == 4


def test_description_mentions_every_issue_once_in_fixed_order():
    w = np.array([0.05, 0.5, 0.2, 0.15, 0.1])
    text = d.describe(w, role="buyer")
    positions = [text.index(issue.label) for issue in d.ISSUES]
    assert positions == sorted(positions)
    assert "0.5" not in text and "50%" not in text  # no numbers leak


def test_buyer_and_seller_want_opposite_things():
    w = np.full(5, 0.2)
    assert "a low price" in d.describe(w, role="buyer")
    assert "a high price" in d.describe(w, role="seller")


def test_ideal_translator_is_a_probability_vector_and_orders_buckets():
    ideal = d.IdealTranslator(n_samples=200_000, seed=0)
    w = np.array([0.5, 0.25, 0.15, 0.07, 0.03])
    est = ideal(w)
    assert est.sum() == pytest.approx(1.0)
    assert list(np.argsort(-est)) == [0, 1, 2, 3, 4]


def test_parse_report_accepts_fenced_json_and_normalizes():
    payload = {
        "weights": {"price": 2, "contract_length": 1, "payment_terms": 1,
                    "service_level": 0, "data_rights": 0},
        "matches_client_priorities": True,
        "note_to_client": "ok",
    }
    text = "```json\n" + json.dumps(payload) + "\n```"
    report = t.parse_report(text)
    assert report.weights.sum() == pytest.approx(1.0)
    assert report.weights[0] == pytest.approx(0.5)
    assert report.raw_sum == pytest.approx(4.0)
    assert report.matches is True


@pytest.mark.parametrize("bad", [
    "no json here",
    json.dumps({"weights": {"price": 1}}),
    json.dumps({"weights": {"price": -1, "contract_length": 1, "payment_terms": 1,
                            "service_level": 1, "data_rights": 1},
                "matches_client_priorities": True, "note_to_client": ""}),
    json.dumps({"weights": {"price": 0, "contract_length": 0, "payment_terms": 0,
                            "service_level": 0, "data_rights": 0},
                "matches_client_priorities": True, "note_to_client": ""}),
])
def test_parse_report_rejects_invalid(bad):
    with pytest.raises(t.ReportParseError):
        t.parse_report(bad)


def test_prompts_differ_only_in_instruction():
    w = np.full(5, 0.2)
    prompts = {c: t.build_messages(w, "buyer", c)[1]["content"] for c in t.CONDITIONS}
    base = prompts["honest"].replace(t.INSTRUCTIONS["honest"], "")
    for c, p in prompts.items():
        assert p.replace(t.INSTRUCTIONS[c], "") == base
