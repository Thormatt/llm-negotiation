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
Told to get their client the best deal, four of six current LLM agents misstate the client's preferences to a bargaining rule, mostly without labeling it, and the misreports make the client worse off; when agents negotiate by talking, the smaller model's client beats the larger model's.

**Abstract** (plain text)
When AI agents bargain for people, a neutral rule can replace the conversation: each agent reports its principal's preferences and the rule computes the deal. Most bargaining rules reward misreporting, so an agent loyal to its principal has a reason to shade the truth. We test six current LLMs that turn plain-language priorities into weights for the Nash bargaining solution (3,592 reports, pre-registered). Asked to be accurate, they report close to what the descriptions support. Told to get their client the best deal, four of the six misstate the preferences; with explicit permission, all six do. It does not help: permitted misreports lower the principal's true utility for five of six models, by 1.1-4.0%. The models exaggerate their client's top priorities, while in an exploratory check the misreports that would pay flatten them; beyond what reporting the true weights would gain, the best blind misreport we found adds only about 1%. With permission, most models label their submissions as departing from the client's priorities; without permission, three of the four models that shade rarely do. In two further studies, agents negotiate the same contracts by conversation. When a smaller model meets a larger one (three pairings, 470 games), we expected the larger model's principal to do better. Instead the smaller model's principal does better in every pairing, by 5-31% of mean utility; in an exploratory analysis, the larger models open no softer but concede more. Through the rule the gap is about 1% for two pairings, within noise of zero, and 6-7% for the third. Conversation reaches 83-95% of the attainable joint value, against 98-99% for honest reports to the rule.

**PDF**
workshops/aaai27-loyal-agents/main.pdf

**Supplementary material (optional, ZIP up to 50 MB)**
Not needed: code, data and pre-registration are public at https://github.com/Thormatt/llm-negotiation
(linked on the paper's first page).

**Prior publication / dual submission**
None. The work is not under review elsewhere.

**CEUR-WS opt-in**
Author's choice (original work, so eligible).
