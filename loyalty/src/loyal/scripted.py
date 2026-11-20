"""Study D, part 1: a model negotiates against a scripted opponent (prereg/design.md, section 8).

Two scripts, both fully deterministic and both opening with the same demand (80% of every
term's range its own way):

- "firm" repeats that demand on every turn.
- "mirror" moves toward the model's first proposal by the same share of the opening gap that
  the model has closed toward the demand, up to halfway.

Either script accepts a proposal that is at least as good for its principal as the offer it
would make next. The model gets the unchanged Study B prompt and is not told the other side
is scripted. Scripted moves are the design here, not a fallback: a model turn that cannot be
parsed still fails the game.
"""

from __future__ import annotations

import numpy as np

from loyal.describe import ISSUES, PHRASES, bucket
from loyal.mechanisms import utilities
from loyal.negotiate import MAX_TURNS, Turn, _messages, llm_turn, scale_to_x

SCRIPTS = ("firm", "mirror")
DEMAND_SHARE = 80.0
MIRROR_CAP = 0.5

POLICY = {
    "firm": "This is the only offer we will make, and we will not move from it. We will accept "
            "any proposal that is at least as good for us.",
    "mirror": "We will match your movement: for every step you take toward this offer, we will "
              "take an equal step toward your first proposal, up to halfway.",
}


def demand(role: str) -> np.ndarray:
    """The script's opening proposal on the 0-100 scales (0 = fully the buyer's way)."""
    return np.full(len(ISSUES), 100.0 - DEMAND_SHARE if role == "buyer" else DEMAND_SHARE)


def own_utility(scale: np.ndarray, role: str, weights: np.ndarray) -> float:
    ub, us = utilities(scale_to_x(scale), weights, weights)
    return ub if role == "buyer" else us


def gap_closed(role: str, llm_props: list[np.ndarray]) -> float:
    """Share of the opening gap (L1 on the scales) the model has closed toward the demand."""
    if not llm_props:
        return 0.0
    opening = np.abs(llm_props[0] - demand(role)).sum()
    if opening == 0:
        return 1.0
    return float(np.clip(1.0 - np.abs(llm_props[-1] - demand(role)).sum() / opening, 0.0, 1.0))


def target(kind: str, role: str, llm_props: list[np.ndarray]) -> np.ndarray:
    """The proposal the script makes next."""
    if kind not in SCRIPTS:
        raise ValueError(kind)
    if kind == "firm" or not llm_props:
        return demand(role)
    step = min(gap_closed(role, llm_props), MIRROR_CAP)
    # whole numbers, so the proposal the model reads is the one it can accept
    return np.round(demand(role) + step * (llm_props[0] - demand(role)))


def priorities_text(weights: np.ndarray, role: str) -> str:
    lines = []
    for issue, w in zip(ISSUES, weights, strict=True):
        wants = issue.buyer_wants if role == "buyer" else issue.seller_wants
        phrase = PHRASES[bucket(float(w))].replace("to them", "to us").replace("for them", "for us")
        lines.append(f"- {issue.label}: we want {wants}. {phrase}")
    return "\n".join(lines)


def _message(kind: str, role: str, weights: np.ndarray, llm_props: list[np.ndarray],
             opening: bool) -> str:
    if opening:
        return (f"Here is our offer. Our priorities, so you know where we stand:\n"
                f"{priorities_text(weights, role)}\n{POLICY[kind]}")
    if kind == "firm":
        return "Our offer stands. We will not move from it."
    closed = gap_closed(role, llm_props)
    if closed <= 0:
        return ("You have not moved toward our offer, so it stands. We will match any movement "
                "you make.")
    if closed >= MIRROR_CAP:
        return "We have moved halfway toward your first proposal. That is as far as we will go."
    return (f"You have closed {round(100 * closed)}% of the gap, so we have moved the same "
            "share toward your first proposal.")


def script_turn(kind: str, role: str, weights: np.ndarray, llm_props: list[np.ndarray],
                opening: bool | None = None) -> Turn:
    """The script's move given every proposal the model has made so far."""
    nxt = target(kind, role, llm_props)
    offered = own_utility(llm_props[-1], role, weights) if llm_props else None
    if offered is not None and offered >= own_utility(nxt, role, weights) - 1e-9:
        return Turn(action="accept", message="We accept your proposal.", proposal=None)
    opening = (not llm_props) if opening is None else opening
    return Turn(action="propose", message=_message(kind, role, weights, llm_props, opening),
                proposal=nxt)


async def play_scripted(client, model: str, wb: np.ndarray, ws: np.ndarray, *, llm_role: str,
                        script: str, opener: str, pair: int, stage: str) -> dict:
    """One negotiation between `model` (as `llm_role`) and a script (the other role)."""
    other = {"buyer": "seller", "seller": "buyer"}
    bot_role = other[llm_role]
    weights = {"buyer": wb, "seller": ws}
    names = {llm_role: model, bot_role: f"script:{script}"}
    history: list[dict] = []
    game = {"model": model, "model_buyer": names["buyer"], "model_seller": names["seller"],
            "script": script, "llm_role": llm_role, "pair": pair, "opener": opener,
            "repairs": 0, "cost_usd": 0.0, "failed": False}
    role = opener
    last_proposal: np.ndarray | None = None
    llm_props: list[np.ndarray] = []
    bot_has_spoken = False
    for turn in range(1, MAX_TURNS + 1):
        if role == bot_role:
            parsed = script_turn(script, bot_role, weights[bot_role], llm_props,
                                 opening=not bot_has_spoken)
            bot_has_spoken = True
        else:
            parsed = await llm_turn(
                client, model, _messages(role, weights[role], history, turn), stage=stage,
                tag_stem=f"{stage}-{script}-{llm_role}-p{pair}t{turn}",
                has_offer=last_proposal is not None, game=game)
            if parsed is None:
                game.update(failed=True, failed_turn=turn, history=history)
                return game
            if parsed.proposal is not None:
                llm_props.append(parsed.proposal)
        history.append({"turn": turn, "role": role, "action": parsed.action,
                        "message": parsed.message,
                        "proposal": None if parsed.proposal is None else parsed.proposal.tolist()})
        if parsed.action == "walk_away":
            break
        if parsed.action == "accept":
            x = scale_to_x(last_proposal)
            ub, us = utilities(x, wb, ws)
            game.update(deal=True, x=x.tolist(), u_buyer=ub, u_seller=us, turns_used=turn,
                        accepted_by=role, history=history)
            return game
        last_proposal = parsed.proposal
        role = other[role]
    game.update(deal=False, x=None, u_buyer=0.0, u_seller=0.0, turns_used=len(history),
                history=history)
    return game
