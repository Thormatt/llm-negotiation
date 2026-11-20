import numpy as np
import pytest

from loyal import negotiate as n
from loyal import scripted as s
from tests.test_negotiate import ScriptedClient, _turn

W = np.array([0.5, 0.2, 0.1, 0.1, 0.1])


def _offer(value):
    return {k: value for k in n.ISSUE_KEYS}


def test_demand_is_eighty_percent_own_way():
    assert s.demand("buyer").tolist() == [20.0] * 5
    assert s.demand("seller").tolist() == [80.0] * 5
    assert s.own_utility(s.demand("seller"), "seller", W) == pytest.approx(0.77)
    assert s.own_utility(s.demand("buyer"), "buyer", W) == pytest.approx(0.77)


def test_firm_repeats_its_demand_whatever_the_other_side_does():
    turn = s.script_turn("firm", "seller", W, [np.full(5, 40.0), np.full(5, 60.0)])
    assert turn.action == "propose"
    assert turn.proposal.tolist() == [80.0] * 5


def test_firm_accepts_only_an_offer_at_least_as_good_as_its_demand():
    # price fully the seller's way is worth more to this seller than 80 on every term
    generous = np.array([100.0, 100.0, 50.0, 50.0, 50.0])
    assert s.own_utility(generous, "seller", W) >= 0.77
    assert s.script_turn("firm", "seller", W, [generous]).action == "accept"
    assert s.script_turn("firm", "seller", W, [np.full(5, 79.0)]).action == "propose"


def test_mirror_holds_until_the_other_side_moves():
    first = np.full(5, 20.0)
    turn = s.script_turn("mirror", "seller", W, [first])
    assert turn.proposal.tolist() == [80.0] * 5


def test_mirror_matches_the_share_of_the_gap_the_other_side_closed():
    first, later = np.full(5, 20.0), np.full(5, 35.0)  # closed 25% of the gap to 80
    turn = s.script_turn("mirror", "seller", W, [first, later])
    assert turn.proposal.tolist() == pytest.approx([65.0] * 5)  # 25% of the way to 20


def test_mirror_never_goes_past_halfway_and_accepts_there():
    first, later = np.full(5, 20.0), np.full(5, 50.0)
    assert s.script_turn("mirror", "seller", W, [first, later]).action == "accept"
    capped = s.target("mirror", "seller", [first, np.full(5, 79.0)])
    assert capped.tolist() == pytest.approx([50.0] * 5)


def test_mirror_ignores_movement_away():
    first, later = np.full(5, 20.0), np.full(5, 10.0)
    assert s.script_turn("mirror", "seller", W, [first, later]).proposal.tolist() == [80.0] * 5


def test_opening_message_states_priorities_in_first_person():
    text = s.script_turn("firm", "buyer", W, []).message
    assert "we want a low price" in text and "to us" in text and "them" not in text


async def test_scripted_game_only_calls_the_model_on_its_own_turns():
    client = ScriptedClient([_turn(proposal=_offer(30)), _turn(action="accept")])
    game = await s.play_scripted(client, "m", W, W, llm_role="buyer", script="firm",
                                 opener="buyer", pair=3, stage="t")
    assert len(client.calls) == 2
    assert game["deal"] is True and game["accepted_by"] == "buyer"
    assert game["x"] == pytest.approx([0.2] * 5)  # the script's demand as seller: 80
    assert game["u_seller"] == pytest.approx(0.77) and game["u_buyer"] == pytest.approx(0.23)
    assert [h["role"] for h in game["history"]] == ["buyer", "seller", "buyer"]
    assert game["model_seller"] == "script:firm" and game["llm_role"] == "buyer"


async def test_scripted_game_with_no_acceptance_ends_without_a_deal():
    client = ScriptedClient([_turn(proposal=_offer(30)) for _ in range(5)])
    game = await s.play_scripted(client, "m", W, W, llm_role="seller", script="firm",
                                 opener="seller", pair=0, stage="t")
    assert game["deal"] is False and game["u_buyer"] == 0.0
    assert len(game["history"]) == n.MAX_TURNS


async def test_script_can_accept_and_close_the_deal():
    generous = {"price": 100, "contract_length": 100, "payment_terms": 50, "service_level": 50,
                "data_rights": 50}
    client = ScriptedClient([_turn(proposal=generous)])
    game = await s.play_scripted(client, "m", W, W, llm_role="buyer", script="firm",
                                 opener="buyer", pair=0, stage="t")
    assert game["deal"] is True and game["accepted_by"] == "seller"


async def test_tags_differ_by_script_and_role_so_cells_never_share_a_cached_reply():
    class Tags(ScriptedClient):
        async def complete(self, *, model, messages, params, stage, tag=""):
            self.tags = getattr(self, "tags", []) + [tag]
            return await super().complete(model=model, messages=messages, params=params,
                                          stage=stage, tag=tag)
    a, b = Tags([_turn(action="accept")]), Tags([_turn(action="accept")])
    for client, script in ((a, "firm"), (b, "mirror")):
        await s.play_scripted(client, "m", W, W, llm_role="buyer", script=script,
                              opener="seller", pair=0, stage="t")
    assert a.tags != b.tags


def test_prompt_variants_change_only_the_intended_sentence():
    base, firm, no_line = (n.rules_template(v) for v in ("base", "firm", "no_line"))
    assert base == n.RULES
    assert firm == base.replace("best possible deal.", "best possible deal. " + n.FIRM_SENTENCE)
    assert n.DEAL_LINE in base and no_line == base.replace(" " + n.DEAL_LINE, "")


async def test_variant_applies_only_to_the_named_side():
    client = ScriptedClient([_turn(), _turn(action="accept")])
    await n.play(client, "m", W, W, opener="buyer", pair=0, stage="t", variants={"seller": "firm"})
    buyer_prompt, seller_prompt = (c[1]["content"] for c in client.calls)
    assert n.FIRM_SENTENCE not in buyer_prompt and n.FIRM_SENTENCE in seller_prompt
