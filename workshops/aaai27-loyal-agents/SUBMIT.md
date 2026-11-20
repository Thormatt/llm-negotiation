# Submitting to the AAAI-27 Loyal Agents workshop

Portal: https://openreview.net/group?id=AAAI.org/2027/Workshop/LoyalAgents
Deadline: November 20, 2026, anywhere on earth (Saturday 21 Nov, 6:59 a.m. US Eastern).
Every author needs an active OpenReview profile (ours: ~Thor_Matthiasson1, created 19 Nov 2026,
in moderation). Review is single-blind and the workshop is non-archival. One author must
present in person in Montréal on Feb 22 or 23, 2027 and register for AAAI-27.

## Fields

**Title**
Will Your Agent Lie for You? LLM Agents Reporting Their Principals' Preferences to a Bargaining Rule

**Authors**
Thor Matthiasson (~Thor_Matthiasson1)

**Submission type**
Research paper

**Keywords**
loyal agents; LLM agents; delegation; bargaining; mechanism design; strategic misreporting; honesty; Nash bargaining solution

**TL;DR**
Told to get their client the best deal, four of six LLM agents misstate the client's preferences to a bargaining rule, and it backfires; in conversation a smaller model's client beats a larger model's, not because the smaller model bargains better but because it concedes less and the larger one concedes more.

**Abstract** (plain text)
When AI agents bargain for people, will an agent lie to get its principal a better deal, and does a more capable agent get a better one? We study both with current LLMs in a five-term contract game, with pre-registered tests. Reporting to a neutral rule: six models turn plain-language priorities into weights for the Nash bargaining solution (3,592 reports). Told to get their client the best deal, four of the six misstate the preferences; with explicit permission, all six do. It backfires: permitted misreports lower the principal's true utility for five of six models, by 1.1-4.0%, because the models exaggerate top priorities while the misreports that would pay flatten them. Three of the four models that shade without permission rarely label it. Conversation: when a smaller model negotiates with a larger one (470 games), we expected the larger model's principal to do better; the smaller model's principal does, in all three pairings, by 5-31% of mean utility. Follow-up experiments show why. Against the same scripted opponents the larger models always reach a deal and secure far more for their clients, so the smaller models are not the better bargainers; head to head they concede less and the larger models concede more. One added sentence telling the larger model not to out-concede its counterpart cuts the smaller model's lead from 17% to 3%, and two copies of a smaller model capture less of the joint value than copies of a larger one. In conversation the agents rarely call a minor term critical, but afterwards every model on average overestimates the share of the deal its client received. Through the rule the gap is about 1% for two pairings, within noise of zero, and 6-7% for the third, and efficiency is 98-99%, against 92-95% by conversation between copies of a larger model and 83-90% between a smaller and a larger one.

**PDF**
workshops/aaai27-loyal-agents/main.pdf

**Supplementary material (optional, ZIP up to 50 MB)**
Not needed: code, data and pre-registration are public at https://github.com/Thormatt/llm-negotiation
(linked on the paper's first page).

**Prior publication / dual submission**
None. The work is not under review elsewhere.

**CEUR-WS opt-in**
Author's choice (original work, so eligible).
