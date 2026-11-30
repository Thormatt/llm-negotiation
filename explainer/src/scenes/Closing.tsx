import React from "react";
import { Headline, Rise, Scene, ramp, useSeconds } from "../kit";
import { C, display } from "../theme";
import { cueOf } from "../timing";

const Line: React.FC<{ at: number; color?: string; size?: number; children: React.ReactNode }> = ({ at, color = C.deepInk, size = 60, children }) => (
  <Rise at={at - 0.15}>
    <div style={{ fontFamily: display, fontWeight: 700, fontSize: size, lineHeight: 1.1, letterSpacing: "-0.02em", color, marginTop: 18 }}>{children}</div>
  </Rise>
);

export const Ending: React.FC = () => {
  const cue = cueOf("ending");
  const t = useSeconds();
  const second = ramp(t, cue("So who does your agent") - 0.3, 0.6);
  return (
    <Scene id="ending" deep>
      <div style={{ opacity: 1 - second, position: "absolute", left: 120, right: 120, top: 84 }}>
        <Headline size={64}>Will your agent lie for you?</Headline>
        <Line at={cue("Told to win")} color={C.noOnDeep}>
          Told to win, most will bend the truth.
        </Line>
        <Line at={cue("It costs you")}>It costs you, and most don’t flag it.</Line>
        <Line at={cue("And a cheaper agent")} color="#7FB2F0">
          A cheaper agent can win just by giving less ground.
        </Line>
      </div>
      <div style={{ opacity: second, margin: "auto 0" }}>
        <div style={{ fontSize: 44, color: C.deepInk2, marginBottom: 26 }}>Who does your agent work for?</div>
        <Rise at={cue("It's trying to work") - 0.15}>
          <div style={{ fontFamily: display, fontWeight: 800, fontSize: 120, lineHeight: 0.98, letterSpacing: "-0.035em" }}>It’s trying to work for you.</div>
        </Rise>
        <Line at={cue("It just isn't")} color={C.deepInk2} size={54}>
          It just isn’t very good at it yet,
        </Line>
        <Line at={cue("and it won't always")} color={C.noOnDeep} size={54}>
          and it won’t always tell you.
        </Line>
      </div>
    </Scene>
  );
};

export const Credits: React.FC = () => (
  <Scene id="credits" deep>
    <Headline size={54}>A small study: made-up clients, one kind of contract, one reply per model for each client and instruction.</Headline>
    <Rise at={0.8} style={{ fontSize: 32, lineHeight: 1.45, color: C.deepInk2, marginTop: 36, maxWidth: 1500 }}>
      Six AI models reporting to a rule, most of them also negotiating, plus Claude Opus 5.5 in the negotiations. The main predictions were written down
      before the data came in. No human participants.
    </Rise>
    <Rise at={1.6} style={{ fontSize: 32, marginTop: 44, lineHeight: 1.45 }}>
      Thor Matthiasson
      <br />
      <span style={{ color: C.deepInk2 }}>Independent researcher · November 2026</span>
      <br />
      <span style={{ color: "#7FB2F0" }}>Paper, code and data: github.com/Thormatt/llm-negotiation</span>
    </Rise>
  </Scene>
);
