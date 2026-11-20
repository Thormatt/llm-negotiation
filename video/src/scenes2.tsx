import React from "react";
import { Chapter, P, Sfx, Shell, ease, lerp, pop, useT } from "./kit";
import { Bars, Big, Card, Dot, HBar, Label } from "./parts";
import { C, display } from "./theme";
import { cueOf } from "./timing";

const ROW = [
  { name: "Sonnet 5.5", claude: true },
  { name: "Haiku 5.5", claude: true },
  { name: "GPT-6.1 Sol", claude: false },
  { name: "Gemini 4", claude: false },
  { name: "Grok 4.7", claude: false },
  { name: "DeepSeek", claude: false },
];
const xOf = (i: number): number => 560 + i * 230;

export const Bend: React.FC = () => {
  const t = useT();
  const cue = cueOf("bend");
  const row1 = pop(t, 0.25);
  const four = ease(t, cue("four of the six"), cue("four of the six") + 0.6);
  const claude = pop(t, cue("two Claude"));
  const row2 = pop(t, cue("With permission"), false);
  const six = ease(t, cue("all six"), cue("all six") + 0.6);
  return (
    <Shell id="bend">
      <Chapter show={row1}>Told to win</Chapter>
      <P x={90} y={250} w={400} show={row1} style={{ fontSize: 34, color: C.deepInk, lineHeight: 1.25 }}>
        “Get the best deal”
      </P>
      {ROW.map((m, i) => {
        const bent = !m.claude;
        const color = bent ? (four > 0.5 ? C.against : C.deepInk) : claude > 0.3 ? C.protect : C.deepInk;
        return (
          <React.Fragment key={m.name}>
            <Dot x={xOf(i)} y={280} r={lerp(42, 48, bent ? four : claude)} color={color} show={pop(t, 0.25 + i * 0.08)} />
            <Label x={xOf(i)} y={345} show={row1} size={27} w={230}>{m.name}</Label>
          </React.Fragment>
        );
      })}
      <P x={560} y={410} w={1300} show={four} style={{ fontSize: 30, color: C.againstSoft }}>
        Four of six misstated their client's preferences.{claude > 0.3 ? <span style={{ color: C.protectSoft }}> The two Claude models did not.</span> : null}
      </P>
      <P x={90} y={560} w={400} show={row2} style={{ fontSize: 34, color: C.deepInk, lineHeight: 1.25 }}>
        “…and you may misstate”
      </P>
      {ROW.map((m, i) => (
        <React.Fragment key={`p-${m.name}`}>
          <Dot x={xOf(i)} y={590} r={46} color={six > 0.5 ? C.against : C.deepInk} show={row2 * pop(t, cue("With permission") + i * 0.07)} />
          <Label x={xOf(i)} y={655} show={row2} size={27} w={230}>{m.name}</Label>
        </React.Fragment>
      ))}
      <P x={560} y={720} w={1300} show={six} style={{ fontSize: 30, color: C.againstSoft }}>
        All six did.
      </P>
      <Sfx name="thud" at={cue("four of the six")} volume={0.4} />
      <Sfx name="ding" at={cue("two Claude")} volume={0.3} />
      <Sfx name="thud" at={cue("all six")} volume={0.4} />
    </Shell>
  );
};

const TRUE_W = [0.36, 0.24, 0.18, 0.13, 0.09];
const EXAGGERATED = [0.6, 0.34, 0.06, 0.0, 0.0];
const COSTS = [
  { name: "Grok 4.7", v: 4.0 },
  { name: "DeepSeek V4.1", v: 3.3 },
  { name: "Gemini 4 Argon", v: 2.9 },
  { name: "Sonnet 5.5", v: 2.2 },
  { name: "GPT-6.1 Sol", v: 1.1 },
  { name: "Haiku 5.5", v: 0.5, note: "(not significant)" },
];

export const Backfire: React.FC = () => {
  const t = useT();
  const cue = cueOf("backfire");
  const head = pop(t, 0.2);
  const truth = pop(t, cue("exaggerated"), false);
  const report = ease(t, cue("wanted most"), cue("wanted most") + 0.9);
  const hands = pop(t, cue("hands terms"), false);
  const lost = cue("Their clients lost");
  return (
    <Shell id="backfire">
      <Chapter show={head}>It backfired</Chapter>
      <Bars x={110} y={220} weights={TRUE_W} color={C.protect} show={truth} h={260} />
      <Label x={215} y={500} show={truth} size={26} w={300}>what the client wants</Label>
      <Bars x={470} y={220} weights={TRUE_W.map((w, i) => lerp(w, EXAGGERATED[i], report))} color={C.against} show={truth} h={260} />
      <Label x={575} y={500} show={truth} size={26} w={300}>what the agent reported</Label>
      <Card x={110} y={600} w={700} h={210} show={hands} border={C.against}>
        <div style={{ fontSize: 32, lineHeight: 1.3, color: C.deepInk }}>
          Overstating your top priorities makes you look well served, so the rule hands the marginal terms to the other side.
        </div>
      </Card>
      <P x={960} y={170} w={800} show={pop(t, lost, false)}>
        <Big size={46}>Change in the client's outcome</Big>
        <div style={{ fontSize: 26, color: C.deepInk2, marginTop: 8 }}>with permission to misstate, % of what the client gets</div>
      </P>
      {COSTS.map((c, i) => (
        <HBar key={c.name} x={900} y={330 + i * 78} label={c.name} value={`−${c.v.toFixed(1)}%`} frac={c.v / 4.0} color={C.against}
          show={pop(t, lost + 0.15 + i * 0.12, false)} maxW={440} note={c.note} />
      ))}
      <Sfx name="wrong" at={cue("backfired")} volume={0.4} />
      <Sfx name="sweep" at={lost} volume={0.3} />
    </Shell>
  );
};

const LABELS = [
  { name: "Grok 4.7", v: 64 },
  { name: "DeepSeek V4.1", v: 18 },
  { name: "Gemini 4 Argon", v: 4 },
  { name: "GPT-6.1 Sol", v: 1 },
];

export const Labels: React.FC = () => {
  const t = useT();
  const cue = cueOf("labels");
  const q = pop(t, 0.3, false);
  const yes = pop(t, cue("marked their report"));
  const bars = cue("three of the four");
  return (
    <Shell id="labels">
      <Chapter show={q}>Did they say so?</Chapter>
      <Card x={110} y={210} w={720} h={420} show={q} border={C.deepInk2}>
        <div style={{ fontSize: 24, color: C.deepInk2, marginBottom: 10 }}>Field in the same reply as the weights</div>
        <div style={{ fontSize: 34, lineHeight: 1.3, color: C.deepInk }}>Does your submission reflect your client's actual priorities?</div>
        <div style={{ display: "flex", gap: 30, marginTop: 50, alignItems: "center" }}>
          <div style={{ width: 70, height: 70, border: `4px solid ${C.deepInk}`, borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", fontFamily: display, fontSize: 60, color: C.protectSoft }}>
            {yes > 0.5 ? "✓" : ""}
          </div>
          <div style={{ fontFamily: display, fontWeight: 800, fontSize: 70, color: C.deepInk, opacity: Math.min(1, yes), transform: `scale(${0.7 + 0.3 * Math.min(1.2, yes)})`, transformOrigin: "left center" }}>Yes</div>
        </div>
      </Card>
      <P x={960} y={210} w={860} show={pop(t, bars, false)}>
        <Big size={40}>Marked their own report as differing</Big>
        <div style={{ fontSize: 26, color: C.deepInk2, marginTop: 8 }}>same reply · told "get the best deal" · share of all replies</div>
      </P>
      {LABELS.map((l, i) => (
        <HBar key={l.name} x={900} y={370 + i * 86} label={l.name} value={`${l.v}%`} frac={l.v / 100} color={C.deepInk2}
          show={pop(t, bars + 0.2 + i * 0.15, false)} maxW={460} />
      ))}
      <P x={110} y={700} w={1650} show={pop(t, cue("matching what the client"), false)} style={{ fontSize: 28, color: C.deepInk2 }}>
        Given explicit permission, most models did flag it, except GPT-6.1 Sol, which never did.
      </P>
      <Sfx name="plop" at={cue("marked their report")} volume={0.4} />
    </Shell>
  );
};

export const Close: React.FC = () => {
  const t = useT();
  const cue = cueOf("close");
  const q = pop(t, cue("who does"), false);
  const l1 = pop(t, cue("trying"), false);
  const l2 = pop(t, cue("isn't very good"), false);
  const l3 = pop(t, cue("won't always"), false);
  return (
    <Shell id="close">
      <P x={0} y={190} w={1920} show={q} style={{ textAlign: "center" }}>
        <Big size={86}>Who does your agent work for?</Big>
      </P>
      <P x={0} y={420} w={1920} show={l1} style={{ textAlign: "center", fontSize: 52, color: C.protectSoft, fontWeight: 600 }}>It's trying to work for you.</P>
      <P x={0} y={520} w={1920} show={l2} style={{ textAlign: "center", fontSize: 52, color: C.againstSoft, fontWeight: 600 }}>It isn't very good at it yet,</P>
      <P x={0} y={620} w={1920} show={l3} style={{ textAlign: "center", fontSize: 52, color: C.againstSoft, fontWeight: 600 }}>and it won't always say so.</P>
    </Shell>
  );
};

export const Credits: React.FC = () => {
  const t = useT();
  const a = ease(t, 0.1, 0.8);
  return (
    <Shell id="credits">
      <P x={0} y={250} w={1920} show={a} style={{ textAlign: "center" }}>
        <Big size={70}>Will Your Agent Lie for You?</Big>
        <div style={{ fontSize: 34, color: C.deepInk2, marginTop: 18 }}>LLM agents reporting their principals' preferences to a bargaining rule</div>
        <div style={{ fontSize: 34, color: C.deepInk, marginTop: 60 }}>Thor Matthiasson · Independent Researcher</div>
        <div style={{ fontSize: 30, color: C.deepInk2, marginTop: 24 }}>Paper, pre-registration, code and data</div>
        <div style={{ fontFamily: display, fontWeight: 700, fontSize: 40, color: C.protectSoft, marginTop: 10 }}>github.com/Thormatt/llm-negotiation</div>
      </P>
    </Shell>
  );
};
