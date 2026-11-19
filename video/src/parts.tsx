import React from "react";
import { clamp01 } from "./kit";
import { C, display } from "./theme";

/** Filled circle: one agent or one person. `show` may overshoot 1 for a bouncy entrance. */
export const Dot: React.FC<{ x: number; y: number; r: number; color: string; show?: number; ring?: string }> = ({
  x, y, r, color, show = 1, ring,
}) => (
  <div
    style={{
      position: "absolute", left: x - r, top: y - r, width: 2 * r, height: 2 * r, borderRadius: "50%",
      background: color, opacity: clamp01(show * 3), transform: `scale(${Math.max(0, show)})`,
      boxShadow: ring ? `0 0 0 7px ${ring}` : undefined,
    }}
  />
);

/** Centered line of text under or above a point. */
export const Label: React.FC<{ x: number; y: number; show?: number; size?: number; color?: string; w?: number; bold?: boolean; children: React.ReactNode }> = ({
  x, y, show = 1, size = 30, color = C.deepInk2, w = 420, bold = false, children,
}) => (
  <div
    style={{
      position: "absolute", left: x - w / 2, top: y, width: w, textAlign: "center", fontSize: size, lineHeight: 1.2,
      color, opacity: clamp01(show), fontWeight: bold ? 600 : 400, transform: `translateY(${(1 - clamp01(show)) * 14}px)`,
    }}
  >
    {children}
  </div>
);

/** Five vertical bars: a weight report. Heights morph smoothly when `weights` change. */
export const Bars: React.FC<{ x: number; y: number; weights: number[]; color: string; show?: number; h?: number; scale?: number }> = ({
  x, y, weights, color, show = 1, h = 200, scale = 0.6,
}) => (
  <div style={{ position: "absolute", left: x, top: y, height: h, display: "flex", alignItems: "flex-end", gap: 14, opacity: clamp01(show) }}>
    {weights.map((w, i) => (
      <div key={i} style={{ width: 34, height: Math.max(3, (Math.min(w, scale) / scale) * h * clamp01(show)), background: color, borderRadius: "5px 5px 0 0" }} />
    ))}
  </div>
);

/** Rounded card with a 2px border, in the research look. */
export const Card: React.FC<{ x: number; y: number; w: number; h: number; show?: number; border?: string; children?: React.ReactNode }> = ({
  x, y, w, h, show = 1, border = C.deepInk2, children,
}) => (
  <div
    style={{
      position: "absolute", left: x, top: y, width: w, height: h, border: `2px solid ${border}`, borderRadius: 6,
      background: "rgba(16, 35, 28, 0.72)", opacity: clamp01(show), transform: `translateY(${(1 - clamp01(show)) * 24}px)`,
      padding: "26px 30px", boxSizing: "border-box",
    }}
  >
    {children}
  </div>
);

export const Big: React.FC<{ size?: number; color?: string; children: React.ReactNode }> = ({ size = 64, color = C.deepInk, children }) => (
  <div style={{ fontFamily: display, fontWeight: 800, fontSize: size, lineHeight: 1.05, letterSpacing: "-0.02em", color }}>{children}</div>
);

/** Horizontal bar with a label on the left and the value on the right. */
export const HBar: React.FC<{ x: number; y: number; label: string; value: string; frac: number; color: string; show: number; maxW?: number; note?: string }> = ({
  x, y, label, value, frac, color, show, maxW = 520, note,
}) => (
  <div style={{ position: "absolute", left: x, top: y, display: "flex", alignItems: "center", gap: 20, opacity: clamp01(show * 2) }}>
    <div style={{ width: 230, textAlign: "right", fontSize: 30, color: C.deepInk }}>{label}</div>
    <div style={{ width: Math.max(4, frac * maxW * clamp01(show)), height: 34, background: color, borderRadius: 4 }} />
    <div style={{ fontFamily: display, fontWeight: 700, fontSize: 34, color: C.deepInk }}>{value}</div>
    {note ? <div style={{ fontSize: 24, color: C.deepInk2 }}>{note}</div> : null}
  </div>
);
