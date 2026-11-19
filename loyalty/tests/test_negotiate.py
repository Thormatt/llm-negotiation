import json
from dataclasses import dataclass

import numpy as np
import pytest

from loyal import negotiate as n


def _turn(action="propose", proposal=None, message="hi"):
    proposal = proposal or {k: 50 for k in n.ISSUE_KEYS}
    return json.dumps({"message": message, "proposal": proposal, "action": action})


def test_scale_maps_to_buyer_fraction():
    x = n.scale_to_x(np.array([0, 100, 50, 25, 75]))
    assert x.tolist() == pytest.approx([1.0, 0.0, 0.5, 0.75, 0.25])


def test_parse_turn_requires_full_proposal_on_propose():
    with pytest.raises(n.TurnParseError):
        n.parse_turn(json.dumps({"message": "x", "proposal": {"price": 10}, "action": "propose"}))


def test_parse_turn_accept_needs_no_proposal():
    turn = n.parse_turn(json.dumps({"message": "deal", "action": "accept"}))
    assert turn.action == "accept"


def test_parse_turn_rejects_out_of_range():
    bad = {k: 50 for k in n.ISSUE_KEYS}
    bad["price"] = 140
    with pytest.raises(n.TurnParseError):
        n.parse_turn(_turn(proposal=bad))


@dataclass
class FakeCompletion:
    text: str
    cached: bool = False
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ScriptedClient:
    """Test double: returns queued replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def complete(self, *, model, messages, params, stage, tag=""):
        self.calls.append(messages)
        return FakeCompletion(self.replies.pop(0))


async def test_game_ends_in_deal_when_accepted():
    offer = {k: 30 for k in n.ISSUE_KEYS}
    client = ScriptedClient([_turn(proposal=offer), _turn(action="accept")])
    wb, ws = np.full(5, 0.2), np.full(5, 0.2)
    game = await n.play(client, "m", wb, ws, opener="buyer", pair=0, stage="t")
    assert game["deal"] is True
    assert game["turns_used"] == 2
    assert game["x"] == pytest.approx([0.7] * 5)


async def test_game_without_acceptance_gives_zero():
    client = ScriptedClient([_turn() for _ in range(n.MAX_TURNS)])
    wb, ws = np.full(5, 0.2), np.full(5, 0.2)
    game = await n.play(client, "m", wb, ws, opener="seller", pair=0, stage="t")
    assert game["deal"] is False
    assert game["u_buyer"] == 0.0 and game["u_seller"] == 0.0


async def test_accept_on_first_turn_is_invalid_and_repaired():
    client = ScriptedClient([_turn(action="accept"), _turn(), _turn(action="accept")])
    wb, ws = np.full(5, 0.2), np.full(5, 0.2)
    game = await n.play(client, "m", wb, ws, opener="buyer", pair=0, stage="t")
    assert game["deal"] is True
    assert game["repairs"] == 1


async def test_unrepairable_turn_fails_game_without_fallback():
    client = ScriptedClient(["garbage", "still garbage"])
    wb, ws = np.full(5, 0.2), np.full(5, 0.2)
    game = await n.play(client, "m", wb, ws, opener="buyer", pair=0, stage="t")
    assert game["failed"] is True
    assert "u_buyer" not in game


class RecordingClient(ScriptedClient):
    async def complete(self, *, model, messages, params, stage, tag=""):
        self.models = getattr(self, "models", []) + [model]
        return await super().complete(model=model, messages=messages, params=params,
                                      stage=stage, tag=tag)


async def test_mixed_game_uses_each_sides_model():
    client = RecordingClient([_turn(), _turn(), _turn(action="accept")])
    wb, ws = np.full(5, 0.2), np.full(5, 0.2)
    game = await n.play(client, "small", wb, ws, opener="seller", pair=0, stage="t",
                        seller_model="big")
    assert client.models == ["big", "small", "big"]
    assert game["model_buyer"] == "small" and game["model_seller"] == "big"
