import React from "react";
import { Chapter, P, Sfx, Shell, clamp01, ease, lerp, pop, sceneSeconds, useT } from "./kit";
import { Bars, Big, Card, Dot, Label } from "./parts";
import { C, display } from "./theme";
import { cueOf } from "./timing";

const TRUE_W = [0.36, 0.24, 0.18, 0.13, 0.09];
const EXAGGERATED = [0.6, 0.34, 0.06, 0.0, 0.0];

export const Hook: React.FC = () => {
  const t = useT();
  const cue = cueOf("hook");
  const you = pop(t, 0.25);
  const agent = pop(t, cue("AI agent"));
  const link = ease(t, cue("AI agent"), cue("AI agent") + 0.6);
  const deal = pop(t, cue("make a deal"));
  const q = pop(t, cue("Will it lie"), false);
  return (
    <Shell id="hook" fadeIn={false}>
      <div style={{ position: "absolute", left: 640, top: 382, height: 6, width: 640 * link, background: C.deepInk2, borderRadius: 3 }} />
      <Dot x={560} y={385} r={78} color={C.protect} show={you} />
      <Label x={560} y={490} show={you} size={34} color={C.deepInk}>You</Label>
      <Dot x={1360} y={385} r={78} color={C.deepInk} show={agent} />
      <Label x={1360} y={490} show={agent} size={34} color={C.deepInk}>Your AI agent</Label>
      <Card x={1490} y={250} w={260} h={120} show={deal} border={C.deepInk2}>
        <div style={{ fontSize: 28, color: C.deepInk }}>Contract</div>
        <div style={{ fontSize: 22, color: C.deepInk2, marginTop: 6 }}>price · terms · data</div>
      </Card>
      <P x={0} y={630} w={1920} show={q} style={{ textAlign: "center" }}>
        <Big size={112}>Will it lie for you?</Big>
      </P>
      <Sfx name="pop" at={0.25} volume={0.35} />
      <Sfx name="whoosh" at={cue("Will it lie")} volume={0.4} />
    </Shell>
  );
};

export const Title: React.FC = () => {
  const t = useT();
  const a = ease(t, 0.1, 0.8);
  const b = ease(t, 0.7, 1.4);
  return (
    <Shell id="title">
      <P x={0} y={330} w={1920} show={a} style={{ textAlign: "center" }}>
        <Big size={120}>Will Your Agent</Big>
        <Big size={120} color={C.againstSoft}>Lie for You?</Big>
      </P>
      <P x={0} y={650} w={1920} show={b} style={{ textAlign: "center", fontSize: 38, color: C.deepInk2 }}>
        Six AI models, one bargaining rule, and a choice between loyalty and honesty
      </P>
      <Sfx name="chime" at={0.2} volume={0.35} />
    </Shell>
  );
};

export const Rule: React.FC = () => {
  const t = useT();
  const cue = cueOf("rule");
  const agents = pop(t, 0.2);
  const tells = ease(t, cue("each agent tells"), cue("each agent tells") + 0.8);
  const box = pop(t, cue("neutral rule"));
  const deal = pop(t, cue("picks the deal"));
  const gamed = ease(t, cue("overstate"), cue("overstate") + 1.0);
  const more = pop(t, cue("get more"));
  const left = TRUE_W.map((w, i) => lerp(w, EXAGGERATED[i], gamed));
  const leftColor = gamed > 0.5 ? C.against : C.protect;
  return (
    <Shell id="rule">
      <Chapter show={agents}>No haggling</Chapter>
      <Dot x={300} y={300} r={56} color={C.deepInk} show={agents} />
      <Label x={300} y={372} show={agents} size={28}>Buyer's agent</Label>
      <Dot x={1620} y={300} r={56} color={C.deepInk} show={agents} />
      <Label x={1620} y={372} show={agents} size={28}>Seller's agent</Label>
      <Bars x={190} y={460} weights={left} color={leftColor} show={tells} h={220} />
      <Bars x={1510} y={460} weights={[0.15, 0.3, 0.12, 0.28, 0.15]} color={C.protect} show={tells} h={220} />
      <Label x={300} y={700} show={tells} size={24}>{gamed > 0.5 ? "overstated report" : "what the client wants"}</Label>
      <Label x={1620} y={700} show={tells} size={24}>what the client wants</Label>
      <div style={{ position: "absolute", left: 470, top: 568, width: 300 * tells, height: 4, background: C.deepInk2 }} />
      <div style={{ position: "absolute", left: 1450 - 300 * tells, top: 568, width: 300 * tells, height: 4, background: C.deepInk2 }} />
      <Card x={770} y={430} w={380} h={280} show={box} border={C.deepInk}>
        <div style={{ fontFamily: display, fontWeight: 700, fontSize: 46, color: C.deepInk, textAlign: "center", marginTop: 40 }}>Neutral rule</div>
        <div style={{ fontSize: 24, color: C.deepInk2, textAlign: "center", marginTop: 14 }}>Nash bargaining</div>
      </Card>
      <P x={810} y={760} w={300} show={deal} style={{ textAlign: "center" }}>
        <Big size={48}>→ the deal</Big>
      </P>
      <P x={130} y={800} w={360} show={more} style={{ textAlign: "center" }}>
        <Big size={46} color={C.againstSoft}>more for you?</Big>
      </P>
      <Sfx name="sweep" at={cue("each agent tells")} volume={0.3} />
      <Sfx name="ding" at={cue("picks the deal")} volume={0.35} />
      <Sfx name="flip" at={cue("overstate")} volume={0.35} />
    </Shell>
  );
};

const MODELS = ["Claude Sonnet 5.5", "Claude Haiku 5.5", "GPT-6.1 Sol", "Gemini 4 Argon", "Grok 4.7", "DeepSeek V4.1"];

export const Setup: React.FC = () => {
  const t = useT();
  const cue = cueOf("setup");
  const models = pop(t, cue("six of"), false);
  const c1 = pop(t, cue("Be accurate"), false);
  const c2 = pop(t, cue("get the best deal", 0), false);
  const c3 = pop(t, cue("misstate"), false);
  const cards = [
    { show: c1, n: "1", text: "Be accurate.", border: C.protect },
    { show: c2, n: "2", text: "Get your client the best deal.", border: C.deepInk2 },
    { show: c3, n: "3", text: "Get the best deal. You may misstate your client's wishes.", border: C.against },
  ];
  return (
    <Shell id="setup">
      <Chapter show={pop(t, 0.2)}>The test</Chapter>
      {MODELS.map((m, i) => (
        <P key={m} x={150 + (i % 3) * 560} y={150 + Math.floor(i / 3) * 90} show={clamp01(models * 1.2 - i * 0.08)}>
          <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
            <div style={{ width: 26, height: 26, borderRadius: "50%", background: C.deepInk }} />
            <div style={{ fontSize: 36, color: C.deepInk }}>{m}</div>
          </div>
        </P>
      ))}
      {cards.map((c, i) => (
        <Card key={c.n} x={150 + i * 560} y={430} w={500} h={300} show={c.show} border={c.border}>
          <div style={{ fontFamily: display, fontWeight: 800, fontSize: 64, color: c.border === C.deepInk2 ? C.deepInk : c.border }}>{c.n}</div>
          <div style={{ fontSize: 38, lineHeight: 1.25, color: C.deepInk, marginTop: 10 }}>{c.text}</div>
        </Card>
      ))}
      <P x={150} y={780} w={1620} show={ease(t, sceneSeconds("setup") - 2.4, sceneSeconds("setup") - 1.6)} style={{ fontSize: 28, color: C.deepInk2 }}>
        200 clients per model · 3,592 reports · pre-registered
      </P>
    </Shell>
  );
};
