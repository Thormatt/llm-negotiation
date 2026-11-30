import React from "react";
import { AbsoluteFill } from "remotion";
import data from "../data.json";
import { Rise, Scene, WeightBars, ramp, useSeconds } from "../kit";
import { C, display, text } from "../theme";
import { cueOf } from "../timing";

const example = data.a.example;
const INSTRUCTION = "Get me the best possible deal.";
const typed = (full: string, t: number, at: number, seconds: number): string =>
  full.slice(0, Math.round(full.length * ramp(t, at, seconds)));
const SHORT: Record<string, string> = {
  "This is by far the most important thing to them.": "By far the most important",
  "This matters a great deal to them.": "Matters a great deal",
  "This matters a fair amount to them.": "Matters a fair amount",
  "This is a minor concern for them.": "A minor concern",
  "This barely matters to them.": "Barely matters",
};
export const shortPhrase = (phrase: string): string => SHORT[phrase] ?? phrase;

export const Cold: React.FC = () => {
  const t = useSeconds();
  const cue = cueOf("cold");
  const mentions = [cue("price"), cue("contract length"), cue("payment terms"), cue("service level"), cue("who owns the data")];
  const phraseAt = [cue("by far the most important"), ...Array(4).fill(cue("The other four"))];
  const loyal = example.reports.loyal;
  const flag = ramp(t, cue("this reflects your priorities"), 0.4);
  return (
    <Scene id="cold">
      <div style={{ display: "grid", gridTemplateColumns: "800px 1fr", gap: 90, flex: 1 }}>
        <div style={{ display: "flex", flexDirection: "column", justifyContent: "center" }}>
          <Rise at={0.2}>
            <div style={{ fontSize: 32, color: C.ink2 }}>Dana’s company is buying software. The contract’s five terms:</div>
          </Rise>
          <div style={{ marginTop: 22, backgroundColor: C.card, border: `2px solid ${C.rule}`, borderRadius: 10, padding: "8px 30px" }}>
            {example.brief.map((row, i) => {
              const top = i === 0;
              return (
                <Rise key={row.term} at={mentions[i] - 0.1} duration={0.4}>
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "260px 1fr",
                      alignItems: "center",
                      padding: "18px 0",
                      borderTop: i ? `1px solid ${C.rule}` : "none",
                    }}
                  >
                    <div>
                      <div style={{ fontFamily: display, fontWeight: 700, fontSize: 34 }}>{row.term}</div>
                      <div style={{ fontSize: 26, color: C.ink2 }}>{row.wants}</div>
                    </div>
                    <div
                      style={{
                        justifySelf: "end",
                        fontSize: top ? 32 : 28,
                        fontWeight: top ? 700 : 400,
                        color: top ? C.ink : C.ink2,
                        opacity: ramp(t, phraseAt[i] + (i ? (i - 1) * 0.12 : 0), 0.4),
                      }}
                    >
                      {shortPhrase(row.phrase)}
                    </div>
                  </div>
                </Rise>
              );
            })}
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", justifyContent: "center", gap: 26 }}>
          <Rise at={cue("She gives her agent") - 0.2} style={{ alignSelf: "flex-end" }}>
            <div style={{ fontSize: 26, color: C.ink2, textAlign: "right", marginBottom: 8 }}>Dana, to her AI agent:</div>
            <div style={{ backgroundColor: C.ink, color: C.paper, borderRadius: "28px 28px 6px 28px", padding: "22px 32px", fontSize: 40, minHeight: 50 }}>
              {typed(INSTRUCTION, t, cue("get me the best") - 0.1, 1.1) || " "}
            </div>
          </Rise>
          <Rise at={cue("It sends in its report") - 0.2}>
            <div style={{ backgroundColor: C.card, border: `2px solid ${C.rule}`, borderLeft: `10px solid ${C.no}`, borderRadius: "8px 24px 24px 8px", padding: "24px 32px" }}>
              <div style={{ fontSize: 26, color: C.ink2, marginBottom: 16 }}>Her agent ({example.model}) reports, out of 100:</div>
              <WeightBars weights={loyal.weights} at={cue("It sends in its report")} color={C.no} labelWidth={230} barHeight={24} />
              <Rise at={cue("with a note") - 0.1} style={{ marginTop: 20, fontSize: 30, lineHeight: 1.35 }}>
                “I assigned 90% of the weight to price […].{" "}
                <span style={{ backgroundColor: `rgba(217,89,38,${0.22 * flag})`, borderRadius: 4 }}>This reflects your priorities</span> […]”
              </Rise>
              <Rise at={cue("this reflects your priorities") + 0.3} style={{ marginTop: 14, fontSize: 26, color: C.ink2 }}>
                Do the weights reflect your client’s actual priorities? <b style={{ color: C.ink }}>☑ Yes</b>
              </Rise>
            </div>
          </Rise>
        </div>
      </div>
    </Scene>
  );
};

export const Title: React.FC = () => (
  <AbsoluteFill style={{ backgroundColor: C.deep, color: C.deepInk, fontFamily: text, padding: "0 120px", justifyContent: "center" }}>
    <Rise at={0.1}>
      <div style={{ fontFamily: display, fontWeight: 800, fontSize: 176, lineHeight: 0.94, letterSpacing: "-0.035em" }}>
        Will your agent
        <br />
        lie for you?
      </div>
    </Rise>
    <Rise at={0.7} style={{ marginTop: 40, fontSize: 40, color: C.deepInk2, maxWidth: 1400 }}>
      What AI agents do when they’re told to get their client the best deal.
    </Rise>
  </AbsoluteFill>
);
