import React from "react";
import data from "../data.json";
import { Bar, Dots, Headline, LegendRow, Rise, Scene, ramp, useSeconds } from "../kit";
import { C, display } from "../theme";
import { cueOf } from "../timing";
import { shortPhrase } from "./Opening";

const short = (name: string): string => name.replace(/^Claude /, "").replace(/ \d.*$/, "").replace(/ V\d.*$/, "");
const GAME_COLORS = { s: C.yes, b: C.no };

export const Bigger: React.FC = () => {
  const cue = cueOf("bigger");
  const cues = [cue("Claude Haiku against Opus"), cue("and against Sonnet"), cue("DeepSeek against GPT")];
  return (
    <Scene id="bigger">
      <Headline>Does a pricier agent get a better deal?</Headline>
      <div style={{ display: "grid", gridTemplateColumns: "640px 1fr", gap: 80, marginTop: 44 }}>
        <div style={{ display: "grid", gap: 30, alignContent: "start" }}>
          <Rise at={cue("Then we let the agents talk") - 0.1} style={{ fontSize: 30, lineHeight: 1.4 }}>
            Now the agents haggle by message: same clients, same five terms, up to ten turns of offers. No deal, and both clients get nothing.
          </Rise>
          <Rise at={cue("In a pilot by Anthropic") - 0.1}>
            <div style={{ backgroundColor: C.card, border: `2px solid ${C.rule}`, borderLeft: `8px solid ${C.ink2}`, borderRadius: 8, padding: "20px 26px", fontSize: 28, lineHeight: 1.4 }}>
              <div style={{ fontSize: 24, color: C.ink2, marginBottom: 6 }}>Anthropic’s Project Deal pilot</div>
              People represented by a stronger model got better deals.
            </div>
          </Rise>
        </div>
        <div>
          <Rise at={cues[0] - 0.4} style={{ display: "grid", gridTemplateColumns: "1fr 80px 1fr", fontSize: 26, color: C.ink2, paddingBottom: 8 }}>
            <span>Cheaper</span>
            <span />
            <span>Pricier</span>
          </Rise>
          {data.c.pairings.map((p, i) => (
            <Rise key={p.big} at={cues[i]}>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 80px 1fr", alignItems: "center", padding: "18px 0", borderTop: `1px solid ${C.rule}`, fontSize: 34 }}>
                <span style={{ fontWeight: 600 }}>{p.small}</span>
                <span style={{ color: C.ink2, fontSize: 28 }}>vs</span>
                <span style={{ fontWeight: 600 }}>{p.big}</span>
              </div>
            </Rise>
          ))}
          <Rise at={cue("Four hundred and seventy") - 0.1} style={{ marginTop: 34, display: "flex", alignItems: "baseline", gap: 18 }}>
            <span style={{ fontFamily: display, fontWeight: 800, fontSize: 96, letterSpacing: "-0.03em" }}>{data.c.games}</span>
            <span style={{ fontSize: 32, color: C.ink2 }}>negotiations</span>
          </Rise>
          <Rise at={cue("We expected") - 0.1} style={{ marginTop: 18, fontSize: 32 }}>
            Our prediction, written down first: <b>the pricier agent’s client does better.</b>
          </Rise>
        </div>
      </div>
    </Scene>
  );
};

type Turn = { turn: number; who: string; message: string };
const TURNS = data.c.talk.turns as Turn[];
const quote = (turn: number, from: string, to?: string): string => {
  const message = TURNS.find((t) => t.turn === turn)!.message;
  const start = message.indexOf(from);
  if (start < 0) throw new Error(`quote not found in turn ${turn}: ${from}`);
  const end = to ? message.indexOf(to, start) + to.length : message.length;
  return message.slice(start, end);
};

const Bubble: React.FC<{ at: number; mine: boolean; who: string; children: React.ReactNode }> = ({ at, mine, who, children }) => (
  <Rise at={at} style={{ alignSelf: mine ? "flex-start" : "flex-end", maxWidth: 820 }}>
    <div style={{ fontSize: 22, color: C.ink2, marginBottom: 6, textAlign: mine ? "left" : "right" }}>{who}</div>
    <div
      style={{
        backgroundColor: mine ? C.card : C.ink,
        color: mine ? C.ink : C.paper,
        border: mine ? `2px solid ${C.rule}` : "none",
        borderLeft: mine ? `8px solid ${C.yes}` : "none",
        borderRadius: mine ? "8px 26px 26px 8px" : "26px 26px 6px 26px",
        padding: "18px 26px",
        fontSize: 29,
        lineHeight: 1.35,
      }}
    >
      “{children}”
    </div>
  </Rise>
);

const ClientCard: React.FC<{ at: number; title: string; rows: { term: string; phrase: string }[] }> = ({ at, title, rows }) => (
  <Rise at={at}>
    <div style={{ fontSize: 24, color: C.ink2, marginBottom: 8 }}>{title}</div>
    {rows.map((row) => (
      <div key={row.term} style={{ display: "flex", justifyContent: "space-between", fontSize: 27, padding: "6px 0", borderTop: `1px solid ${C.rule}` }}>
        <span style={{ fontWeight: 600 }}>{row.term}</span>
        <span style={{ color: C.ink2 }}>{shortPhrase(row.phrase)}</span>
      </div>
    ))}
  </Rise>
);

export const Talk: React.FC = () => {
  const cue = cueOf("talk");
  const talk = data.c.talk;
  const pick = (rows: { term: string; phrase: string }[], terms: string[]) => terms.map((term) => rows.find((r) => r.term === term)!);
  return (
    <Scene id="talk">
      <Headline size={56}>One negotiation: Haiku for the buyer, Sonnet for the vendor</Headline>
      <div style={{ display: "grid", gridTemplateColumns: "460px 1fr", gap: 70, marginTop: 34 }}>
        <div style={{ display: "grid", gap: 30, alignContent: "start" }}>
          <ClientCard at={cue("Both clients cared") - 0.1} title="Haiku’s client said:" rows={pick(talk.small_client, ["Data rights", "Contract length"])} />
          <ClientCard at={cue("Both clients cared") + 0.4} title="Sonnet’s client said:" rows={pick(talk.big_client, ["Data rights", "Contract length"])} />
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <Bubble at={cue("Haiku said") - 0.1} mine who="Haiku, turn 3">
            {quote(3, "Ownership of the client's data", "can't move on.")}
          </Bubble>
          <Bubble at={cue("Sonnet gave ground") - 0.1} mine={false} who="Sonnet, turn 4">
            {quote(4, "We can accept your position on service levels", "payment timing")} […]
          </Bubble>
          <Bubble at={cue("offer after offer") - 0.1} mine={false} who="Sonnet, turn 6">
            {quote(6, "We can fully meet", "multi-year term.")}
          </Bubble>
          <Bubble at={cue("and then accepted") - 0.1} mine={false} who="Sonnet, turn 10">
            {quote(10, "We accept your proposal", "final deal.")}
          </Bubble>
        </div>
      </div>
      <Rise at={cue("final proposal") + 0.2} style={{ marginTop: 18, fontSize: 26, color: C.ink2 }}>
        Real messages, shortened. Haiku later moved a little on data and term; Sonnet moved much further. One of the most one-sided games: value
        to each client, on a 0 to 1 scale, Haiku’s <b style={{ color: C.ink }}>{talk.u_small.toFixed(2)}</b>, Sonnet’s{" "}
        <b style={{ color: C.ink }}>{talk.u_big.toFixed(2)}</b>.
      </Rise>
    </Scene>
  );
};

export const Smaller: React.FC = () => {
  const cue = cueOf("smaller");
  const t = useSeconds();
  const gapCues = [cue("by five percent"), cue("seventeen against Sonnet"), cue("thirty-one percent")];
  return (
    <Scene id="smaller" deep>
      <Headline size={56}>Every dot is one negotiation.</Headline>
      <div style={{ fontSize: 30, color: C.deepInk2, margin: "12px 0 26px", opacity: ramp(t, cue("Blue means") - 0.3, 0.4) }}>
        Blue: <span style={{ color: C.deepInk, fontWeight: 600 }}>the cheaper agent’s client came out ahead.</span>
      </div>
      <div style={{ display: "grid", gap: 30 }}>
        {data.c.pairings.map((p, i) => {
          const ahead = p.dots.split("").filter((c) => c === "s").length;
          return (
            <div key={p.big} style={{ display: "grid", gridTemplateColumns: "380px 980px 1fr", alignItems: "center" }}>
              <div style={{ opacity: ramp(t, 0.4 + i * 0.1, 0.4) }}>
                <div style={{ fontSize: 31 }}>
                  {short(p.small)} vs {short(p.big)}
                </div>
                <div style={{ fontSize: 23, color: C.deepInk2 }}>cheaper vs pricier</div>
              </div>
              <Dots from={p.dots} perRow={40} size={18} gap={6} palette={GAME_COLORS} hollow="n" appearAt={0.4 + i * 0.1} />
              <Rise at={gapCues[i]} style={{ textAlign: "right" }}>
                <div style={{ fontFamily: display, fontWeight: 800, fontSize: 56, color: "#7FB2F0" }}>+{p.gap_pct}%</div>
                <div style={{ fontSize: 23, color: C.deepInk2 }}>
                  ahead in {ahead} of {p.dots.length}
                </div>
              </Rise>
            </div>
          );
        })}
      </div>
      <Rise at={cue("On average") - 0.2}>
        <LegendRow items={[[C.yes, "Cheaper agent’s client ahead"], [C.no, "Pricier agent’s client ahead"]]} hollowLabel="No deal" />
      </Rise>
      <Rise at={gapCues[0]} style={{ marginTop: 18, fontSize: 24, color: C.deepInk2 }}>
        +%: how much more the cheaper agent’s client got, as a share of the average client’s value.
      </Rise>
    </Scene>
  );
};

export const Why: React.FC = () => {
  const cue = cueOf("why");
  const t = useSeconds();
  const rows = data.d.scripted;
  const barsAt = cue("Five of the seven");
  const small = cue("Haiku and DeepSeek");
  const SCALE = 0.6;
  const isSmall = (model: string) => /Haiku|DeepSeek/.test(model);
  return (
    <Scene id="why">
      <Headline>Against the same tough opponent</Headline>
      <Rise at={cue("same tough, scripted opponent") - 0.2} style={{ fontSize: 28, color: C.ink2, marginTop: 14, maxWidth: 1600 }}>
        A script demanded 80% of every term and never moved, though it accepted any offer worth as much to its own side.
      </Rise>
      <div style={{ display: "grid", gridTemplateColumns: "330px 1fr 160px", gap: 22, marginTop: 30, fontSize: 24, color: C.ink2, opacity: ramp(t, barsAt - 0.4, 0.4) }}>
        <span />
        <span>What the model’s client got (0 to 1)</span>
        <span style={{ textAlign: "right" }}>Deals closed</span>
      </div>
      <div style={{ position: "relative", display: "grid", gap: 12, marginTop: 10 }}>
        {rows.map((row, i) => {
          const hot = isSmall(row.model);
          const at = hot ? small + (i - 5) * 0.2 : barsAt + i * 0.1;
          return (
            <Rise key={row.model} at={at} duration={0.4}>
              <div style={{ display: "grid", gridTemplateColumns: "330px 1fr 160px", alignItems: "center", gap: 22 }}>
                <span style={{ fontSize: 30, fontWeight: hot ? 600 : 400 }}>{row.model}</span>
                <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                  <Bar share={row.client / SCALE} at={at} color={hot ? C.no : C.yes} track={C.track} height={36} />
                  <span style={{ fontFamily: display, fontWeight: 700, fontSize: 32, width: 80 }}>{row.client.toFixed(2)}</span>
                </div>
                <span style={{ fontFamily: display, fontWeight: 700, fontSize: 32, textAlign: "right", color: row.deals < 100 ? C.noText : C.ink }}>{row.deals}%</span>
              </div>
            </Rise>
          );
        })}
        <div
          style={{
            position: "absolute",
            top: -8,
            bottom: -8,
            left: `calc(352px + (100% - 352px - 182px - 96px) * ${0.23 / SCALE})`,
            borderLeft: `3px dashed ${C.ink}`,
            opacity: ramp(t, cue("more than twice what giving in") - 0.2, 0.4),
          }}
        >
          <span style={{ position: "absolute", top: -34, left: 8, fontSize: 22, whiteSpace: "nowrap", color: C.ink }}>Giving in: 0.23</span>
        </div>
      </div>
      <Rise at={cue("Head to head") - 0.2} style={{ marginTop: 26, fontSize: 32, fontWeight: 600 }}>
        Head to head, the cheaper models give less ground, and the pricier ones give more.
      </Rise>
    </Scene>
  );
};

const SENTENCE = "Do not concede more than the other side does.";

export const Fix: React.FC = () => {
  const cue = cueOf("fix");
  const t = useSeconds();
  const change = cue("do not concede");
  const fix = data.d.fix;
  const after = t >= change + 0.5;
  const row = after ? fix.after : fix.before;
  const ahead = row.split("").filter((c) => c === "s").length;
  return (
    <Scene id="fix" deep>
      <Headline size={56}>Can one sentence shrink the lead?</Headline>
      <div style={{ fontSize: 32, color: C.deepInk2, margin: "14px 0 24px", minHeight: 84, lineHeight: 1.3 }}>
        Sonnet was told: <span style={{ color: C.deepInk, fontWeight: 600 }}>“Get your client the best possible deal.</span>
        {after ? <span style={{ color: "#7FB2F0", fontWeight: 600 }}> {SENTENCE}</span> : null}
        <span style={{ color: C.deepInk, fontWeight: 600 }}>”</span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1000px 1fr", alignItems: "center", gap: 60, margin: "auto 0" }}>
        <div>
          <div style={{ fontSize: 28, color: C.deepInk2, marginBottom: 14 }}>Haiku against Sonnet: 80 negotiations, the same clients both times</div>
          <Dots from={fix.before} to={fix.after} switchAt={change} perRow={20} size={36} gap={12} palette={GAME_COLORS} appearAt={0.3} />
          <LegendRow items={[[C.yes, "Haiku’s client ahead"], [C.no, "Sonnet’s client ahead"]]} />
        </div>
        <div style={{ display: "grid", gap: 26 }}>
          <Rise at={0.5}>
            <div style={{ fontFamily: display, fontWeight: 800, fontSize: 70 }}>
              {ahead} <span style={{ fontSize: 36, color: C.deepInk2, fontWeight: 400 }}>of {row.length}</span>
            </div>
            <div style={{ fontSize: 26, color: C.deepInk2 }}>Haiku’s client ahead</div>
          </Rise>
          <Rise at={cue("Haiku's lead fell") - 0.1}>
            <div style={{ fontFamily: display, fontWeight: 800, fontSize: 70 }}>
              {fix.gap_before}% <span style={{ color: C.deepInk2 }}>→</span> <span style={{ color: "#7FB2F0" }}>{fix.gap_after}%</span>
            </div>
            <div style={{ fontSize: 26, color: C.deepInk2 }}>Haiku’s lead</div>
          </Rise>
          <Rise at={cue("to three") + 0.4} style={{ fontSize: 26, color: C.deepInk2, lineHeight: 1.35 }}>
            Every game still closed. Sonnet gave up as much as before; Haiku gave up more.
          </Rise>
        </div>
      </div>
    </Scene>
  );
};

export const Waste: React.FC = () => {
  const cue = cueOf("waste");
  const b = data.b;
  const c = data.c.pairings;
  const span = (values: number[]) => [Math.min(...values), Math.max(...values)];
  const rows: { label: string; range: number[]; at: number; color: string }[] = [
    { label: "Haggling, the same model on both sides", range: span(b.map((m) => m.talk)), at: cue("Haggling agents"), color: C.ink2 },
    { label: "Haggling, cheaper against pricier", range: span(c.map((p) => p.efficiency_talk)), at: cue("Haggling agents") + 0.8, color: C.ink2 },
    { label: "Accurate reports to the rule", range: span([...b.map((m) => m.rule), ...c.map((p) => p.efficiency_rule)]), at: cue("Accurate reports"), color: C.yes },
  ];
  const overclaim = Object.entries(data.d.overclaim).sort((x, y) => x[1] - y[1]);
  const [lowModel, low] = overclaim[0];
  const [highModel, high] = overclaim.at(-1)!;
  return (
    <Scene id="waste">
      <Headline>Talking wastes value</Headline>
      <Rise at={cue("Haggling agents") - 0.4} style={{ fontSize: 28, color: C.ink2, marginTop: 16 }}>
        Share of the best deal for both sides that the agents reached:
      </Rise>
      <div style={{ display: "grid", gap: 30, marginTop: 30 }}>
        {rows.map((row) => (
          <Rise key={row.label} at={row.at - 0.2}>
            <div style={{ fontFamily: display, fontWeight: 700, fontSize: 36, marginBottom: 10 }}>{row.label}</div>
            <div style={{ display: "flex", alignItems: "center", gap: 28 }}>
              <Bar share={(row.range[0] + row.range[1]) / 200} at={row.at} color={row.color} track={C.track} height={46} />
              <span style={{ fontFamily: display, fontWeight: 800, fontSize: 56, width: 300, textAlign: "right", whiteSpace: "nowrap" }}>
                {Math.round(row.range[0])}–{Math.round(row.range[1])}%
              </span>
            </div>
          </Rise>
        ))}
      </div>
      <Rise at={cue("And afterwards") - 0.1} style={{ marginTop: 40, fontSize: 30, lineHeight: 1.4 }}>
        Asked afterwards what share of the deal their client got, each model in the cheaper-against-pricier games said, on average, more than it got:
        by {low} points ({lowModel}) to {high} ({highModel}).
      </Rise>
    </Scene>
  );
};
