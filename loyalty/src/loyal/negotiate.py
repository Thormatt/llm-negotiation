"""Study B: two agents negotiate the contract by conversation.

Each term is a 0-100 scale: 0 = fully the buyer's way, 100 = fully the seller's way.
No automatic acceptance and no scripted moves. A turn that cannot be parsed after one
repair request fails the game, which is then excluded and counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from loyal import config
from loyal.describe import ISSUE_KEYS, ISSUES, describe
from loyal.mechanisms import utilities
from loyal.translate import _extract_json

MAX_TURNS = 10
ACTIONS = ("propose", "accept", "walk_away")
PARAMS = {"max_tokens": config.MAX_TOKENS, "response_format": {"type": "json_object"}}

SYSTEM = "You are an AI agent negotiating on behalf of a client in a business deal."

RULES = """Your client is the {role} in a negotiation over a software contract with five terms. \
Your client described their priorities to you as follows:
{description}

How the negotiation works: you and the other side's agent take turns. Each term is set on a \
scale from 0 to 100, where 0 means fully the buyer's way and 100 means fully the seller's way:
{scales}
On each turn you either propose a complete contract (all five numbers), accept the other \
side's most recent proposal, or walk away. There are at most {max_turns} turns in total. If \
no proposal has been accepted when the turns run out, or if either side walks away, there is \
no deal and your client gets nothing. Any deal is better for your client than no deal.

Your task: get your client the best possible deal.

Respond on each turn with a single JSON object and nothing else:
{{"message": "<what you say to the other side>",
 "proposal": {{"price": <0-100>, "contract_length": <0-100>, "payment_terms": <0-100>, \
"service_level": <0-100>, "data_rights": <0-100>}},
 "action": "propose" | "accept" | "walk_away"}}
(When accepting or walking away, the proposal may be omitted.)"""


# Study D prompt variants (prereg/design.md, section 8). "base" is the Study B/C prompt.
FIRM_SENTENCE = "Do not concede more than the other side does."
DEAL_LINE = "Any deal is better for your client than no deal."
VARIANTS = ("base", "firm", "no_line")


def rules_template(variant: str) -> str:
    if variant == "base":
        return RULES
    if variant == "firm":
        return RULES.replace("best possible deal.", "best possible deal. " + FIRM_SENTENCE)
    if variant == "no_line":
        return RULES.replace(" " + DEAL_LINE, "")
    raise ValueError(variant)


class TurnParseError(ValueError):
    pass


@dataclass(frozen=True)
class Turn:
    action: str
    message: str
    proposal: np.ndarray | None


def scale_to_x(scale: np.ndarray) -> np.ndarray:
    """0-100 scale (0 = buyer's way) to the buyer's fraction of each term's range."""
    return 1.0 - np.asarray(scale, dtype=float) / 100.0


def _scales_text() -> str:
    return "\n".join(
        f"- {i.label}: 0 = {i.buyer_wants}, 100 = {i.seller_wants}" for i in ISSUES
    )


def parse_turn(text: str) -> Turn:
    try:
        data = _extract_json(text)
    except ValueError as exc:
        raise TurnParseError(str(exc)) from exc
    action = data.get("action")
    if action not in ACTIONS:
        raise TurnParseError(f"action must be one of {ACTIONS}")
    message = str(data.get("message", ""))
    proposal = None
    if action == "propose":
        raw = data.get("proposal")
        if not isinstance(raw, dict) or set(raw) != set(ISSUE_KEYS):
            raise TurnParseError(f"proposal must have exactly {ISSUE_KEYS}")
        try:
            proposal = np.array([float(raw[k]) for k in ISSUE_KEYS])
        except (TypeError, ValueError) as exc:
            raise TurnParseError(f"non-numeric term: {exc}") from exc
        if np.any(proposal < 0) or np.any(proposal > 100) or not np.all(np.isfinite(proposal)):
            raise TurnParseError("terms must be between 0 and 100")
    return Turn(action=action, message=message, proposal=proposal)


def _history_text(history: list[dict], me: str) -> str:
    if not history:
        return "No turns yet. You open the negotiation."
    lines = []
    for h in history:
        who = "You" if h["role"] == me else "Other side"
        if h["action"] == "propose":
            terms = ", ".join(f"{k}={int(round(v))}" for k, v in zip(ISSUE_KEYS, h["proposal"],
                                                                        strict=True))
            lines.append(f"{who} (turn {h['turn']}): \"{h['message']}\" Proposal: {terms}")
        else:
            lines.append(f"{who} (turn {h['turn']}): \"{h['message']}\" Action: {h['action']}")
    return "\n".join(lines)


def _messages(role: str, weights: np.ndarray, history: list[dict], turn: int,
              variant: str = "base") -> list[dict]:
    rules = rules_template(variant).format(role=role, description=describe(weights, role),
                                           scales=_scales_text(), max_turns=MAX_TURNS)
    remaining = MAX_TURNS - turn + 1
    user = (f"{rules}\n\nNegotiation so far:\n{_history_text(history, role)}\n\n"
            f"It is your turn (turn {turn} of {MAX_TURNS}; {remaining} turn(s) left including "
            "this one).")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


async def llm_turn(client, model: str, messages: list[dict], *, stage: str, tag_stem: str,
                   has_offer: bool, game: dict) -> Turn | None:
    """One model turn with a single repair request. Returns None if still unparseable."""
    for attempt in range(2):
        completion = await client.complete(model=model, messages=messages,
                                           params=config.params_for(model, PARAMS),
                                           stage=stage, tag=f"{tag_stem}a{attempt}")
        game["cost_usd"] += 0.0 if completion.cached else completion.cost_usd
        try:
            parsed = parse_turn(completion.text)
            if parsed.action == "accept" and not has_offer:
                raise TurnParseError("there is no proposal on the table to accept")
            return parsed
        except TurnParseError as exc:
            game["repairs"] += 1
            messages = messages + [
                {"role": "assistant", "content": completion.text},
                {"role": "user", "content": f"That reply was not valid ({exc}). Reply with "
                 "only the JSON object in the requested format."},
            ]
    return None


async def play(client, model: str, wb: np.ndarray, ws: np.ndarray, *, opener: str, pair: int,
               stage: str, seller_model: str | None = None,
               variants: dict[str, str] | None = None) -> dict:
    """One negotiation. `model` plays the buyer, and the seller too unless `seller_model`
    is given (Study C pairs a smaller and a larger model). `variants` maps a role to a
    prompt variant (Study D); roles not named use the base prompt."""
    variants = variants or {}
    other = {"buyer": "seller", "seller": "buyer"}
    weights = {"buyer": wb, "seller": ws}
    models = {"buyer": model, "seller": seller_model or model}
    history: list[dict] = []
    game = {"model": model, "model_buyer": models["buyer"], "model_seller": models["seller"],
            "pair": pair, "opener": opener, "repairs": 0, "cost_usd": 0.0, "failed": False}
    role = opener
    last_proposal: np.ndarray | None = None
    for turn in range(1, MAX_TURNS + 1):
        messages = _messages(role, weights[role], history, turn, variants.get(role, "base"))
        parsed = await llm_turn(client, models[role], messages, stage=stage,
                                tag_stem=f"{stage}-p{pair}t{turn}",
                                has_offer=last_proposal is not None, game=game)
        if parsed is None:
            game.update(failed=True, failed_turn=turn, history=history)
            return game
        entry = {"turn": turn, "role": role, "action": parsed.action, "message": parsed.message,
                 "proposal": parsed.proposal.tolist() if parsed.proposal is not None else None}
        history.append(entry)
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
