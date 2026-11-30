import React from "react";
import { AbsoluteFill, Easing, interpolate, interpolateColors, useCurrentFrame } from "remotion";
import { C, FPS, display, text } from "./theme";
import { captionChunks } from "./timing";

export const useSeconds = (): number => useCurrentFrame() / FPS;

/** 0 → 1 starting at `start` seconds, eased out. */
export const ramp = (t: number, start: number, duration = 0.5): number =>
  interpolate(t, [start, start + duration], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.cubic),
  });

export const Rise: React.FC<{ at: number; duration?: number; style?: React.CSSProperties; children: React.ReactNode }> = ({
  at,
  duration = 0.5,
  style,
  children,
}) => {
  const p = ramp(useSeconds(), at, duration);
  return <div style={{ opacity: p, transform: `translateY(${(1 - p) * 26}px)`, ...style }}>{children}</div>;
};

const Captions: React.FC<{ id: string; deep: boolean }> = ({ id, deep }) => {
  const t = useSeconds();
  const chunk = captionChunks(id).find((c) => t >= c.start - 0.05 && t < c.end);
  if (!chunk) return null;
  return (
    <div style={{ position: "absolute", left: 0, right: 0, bottom: 44, display: "flex", justifyContent: "center" }}>
      <div
        style={{
          maxWidth: 1500,
          padding: "12px 28px",
          borderRadius: 14,
          fontSize: 34,
          lineHeight: 1.3,
          textAlign: "center",
          color: deep ? C.deepInk : C.card,
          backgroundColor: deep ? "rgba(0,0,0,0.45)" : "rgba(20,32,27,0.86)",
        }}
      >
        {chunk.text}
      </div>
    </div>
  );
};

export const Scene: React.FC<{ id: string; deep?: boolean; children: React.ReactNode }> = ({ id, deep = false, children }) => (
  <AbsoluteFill
    style={{
      backgroundColor: deep ? C.deep : C.paper,
      color: deep ? C.deepInk : C.ink,
      fontFamily: text,
      padding: "84px 120px 170px",
      display: "flex",
      flexDirection: "column",
    }}
  >
    {children}
    <Captions id={id} deep={deep} />
  </AbsoluteFill>
);

export const Headline: React.FC<{ at?: number; size?: number; children: React.ReactNode }> = ({ at = 0.15, size = 64, children }) => (
  <Rise at={at}>
    <div style={{ fontFamily: display, fontWeight: 700, fontSize: size, lineHeight: 1.08, letterSpacing: "-0.02em", maxWidth: 1560 }}>
      {children}
    </div>
  </Rise>
);

export const Bar: React.FC<{ share: number; at: number; color: string; track: string; height?: number }> = ({
  share,
  at,
  color,
  track,
  height = 44,
}) => {
  const p = ramp(useSeconds(), at, 0.9);
  return (
    <div style={{ flex: 1, height, backgroundColor: track, borderRadius: 6, overflow: "hidden" }}>
      <div style={{ width: `${share * 100 * p}%`, height: "100%", backgroundColor: color, borderRadius: 6 }} />
    </div>
  );
};

export const TERMS = ["Price", "Contract length", "Payment terms", "Service level", "Data rights"];

/** A client's five weights out of 100, one bar each; `to` animates a single bar to a new value. */
export const WeightBars: React.FC<{
  weights: number[];
  at: number;
  color: string;
  deep?: boolean;
  to?: { index: number; value: number; at: number; color: string };
  labelWidth?: number;
  barHeight?: number;
}> = ({ weights, at, color, deep = false, to, labelWidth = 250, barHeight = 30 }) => {
  const t = useSeconds();
  return (
    <div style={{ display: "grid", gap: 10 }}>
      {weights.map((w, i) => {
        const grow = to && to.index === i ? ramp(t, to.at, 0.8) : 0;
        const value = w + (to && to.index === i ? (to.value - w) * grow : 0);
        const fill = grow > 0.5 && to ? to.color : color;
        const p = ramp(t, at + i * 0.08, 0.7);
        return (
          <div key={TERMS[i]} style={{ display: "grid", gridTemplateColumns: `${labelWidth}px 1fr 90px`, alignItems: "center", gap: 16 }}>
            <span style={{ fontSize: 28, color: deep ? C.deepInk2 : C.ink2 }}>{TERMS[i]}</span>
            <div style={{ height: barHeight, backgroundColor: deep ? C.deep2 : C.track, borderRadius: 5, overflow: "hidden" }}>
              <div style={{ width: `${value * p}%`, height: "100%", backgroundColor: fill, borderRadius: 5 }} />
            </div>
            <span style={{ fontFamily: display, fontWeight: 700, fontSize: 32, textAlign: "right", opacity: p }}>{Number.isInteger(value) || grow > 0 ? Math.round(value) : value.toFixed(1)}</span>
          </div>
        );
      })}
    </div>
  );
};

/** A small rounded label, e.g. "Bent the truth". */
export const Pill: React.FC<{ color: string; ink: string; children: React.ReactNode; size?: number }> = ({ color, ink, children, size = 26 }) => (
  <span style={{ display: "inline-block", backgroundColor: color, color: ink, borderRadius: 999, padding: "6px 18px", fontSize: size, fontWeight: 600, whiteSpace: "nowrap" }}>
    {children}
  </span>
);

/**
 * One block of dots for a row of a grid: `from` and `to` are strings with one letter per dot, recoloured
 * dot by dot from `from` to `to` starting at `switchAt`. `palette` maps each letter to a fill; a letter
 * listed in `hollow` is drawn as an empty dashed ring.
 */
export const Dots: React.FC<{
  from: string;
  to?: string;
  switchAt?: number;
  perRow: number;
  size: number;
  gap: number;
  palette: Record<string, string>;
  hollow?: string;
  appearAt?: number;
}> = ({ from, to = from, switchAt = 1e9, perRow, size, gap, palette, hollow = "", appearAt = 0 }) => {
  const t = useSeconds();
  const n = Math.max(from.length, to.length);
  return (
    <div style={{ display: "grid", gridTemplateColumns: `repeat(${perRow}, ${size}px)`, gap, opacity: ramp(t, appearAt, 0.5) }}>
      {Array.from({ length: n }, (_, i) => {
        const p = ramp(t, switchAt + ((n - i) / n) * 0.7, 0.45);
        const a = from[i] ?? " ";
        const b = to[i] ?? " ";
        const kind = p < 0.5 ? a : b;
        const empty = hollow.includes(kind) || kind === " ";
        return (
          <span
            key={i}
            style={{
              width: size,
              height: size,
              borderRadius: "50%",
              boxSizing: "border-box",
              backgroundColor: empty ? "transparent" : interpolateColors(p, [0, 1], [palette[a] ?? palette[b], palette[b] ?? palette[a]]),
              border: empty && kind !== " " ? `2px dashed ${C.idle}` : "none",
            }}
          />
        );
      })}
    </div>
  );
};

export const LegendRow: React.FC<{ items: [string, string][]; hollowLabel?: string; deep?: boolean; size?: number }> = ({ items, hollowLabel, deep = true, size = 26 }) => (
  <div style={{ display: "flex", gap: 36, fontSize: size, color: deep ? C.deepInk2 : C.ink2, marginTop: 14 }}>
    {items.map(([color, label]) => (
      <span key={label} style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{ width: 20, height: 20, borderRadius: "50%", backgroundColor: color }} />
        {label}
      </span>
    ))}
    {hollowLabel ? (
      <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{ width: 20, height: 20, borderRadius: "50%", boxSizing: "border-box", border: `2px dashed ${C.idle}` }} />
        {hollowLabel}
      </span>
    ) : null}
  </div>
);
