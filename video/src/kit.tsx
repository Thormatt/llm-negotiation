import React from "react";
import { AbsoluteFill, Audio, Easing, Sequence, interpolate, spring, staticFile, useCurrentFrame } from "remotion";
import { C, CAPTIONS, FPS, display, text } from "./theme";
import { captionChunks, sceneFrames } from "./timing";

/** Seconds since the start of the current scene. */
export const useT = (): number => useCurrentFrame() / FPS;
export const clamp01 = (v: number): number => Math.max(0, Math.min(1, v));
export const lerp = (a: number, b: number, p: number): number => a + (b - a) * p;
export const sceneSeconds = (id: string): number => sceneFrames(id) / FPS;

/** 0 before `at`, then springs to 1 (with a little overshoot when bouncy). */
export const pop = (t: number, at: number, bouncy = true): number =>
  t < at
    ? 0
    : spring({ frame: (t - at) * FPS, fps: FPS, config: bouncy ? { damping: 11, mass: 0.55, stiffness: 180 } : { damping: 200 } });

/** Eased 0..1 between two moments. */
export const ease = (t: number, from: number, to: number): number =>
  interpolate(t, [from, to], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp", easing: Easing.inOut(Easing.cubic) });

export type Shot = { at: number; x: number; y: number; zoom: number; over?: number };

/** Camera path: holds each shot, easing into it over `over` seconds starting at `at`. */
export const shotAt = (t: number, shots: Shot[]): { x: number; y: number; zoom: number } =>
  shots.slice(1).reduce(
    (cam, shot) => {
      const p = ease(t, shot.at, shot.at + (shot.over ?? 0.9));
      return { x: lerp(cam.x, shot.x, p), y: lerp(cam.y, shot.y, p), zoom: lerp(cam.zoom, shot.zoom, p) };
    },
    { x: shots[0].x, y: shots[0].y, zoom: shots[0].zoom },
  );

/** Moves the world so that point (x, y) sits at screen center, at the given zoom. */
export const Camera: React.FC<{ x?: number; y?: number; zoom?: number; opacity?: number; children: React.ReactNode }> = ({
  x = 960, y = 540, zoom = 1, opacity = 1, children,
}) => (
  <AbsoluteFill style={{ transformOrigin: "0 0", transform: `translate(${960 - x * zoom}px, ${540 - y * zoom}px) scale(${zoom})`, opacity }}>
    {children}
  </AbsoluteFill>
);

export const Sfx: React.FC<{ name: string; at: number; volume?: number }> = ({ name, at, volume = 0.5 }) => (
  <Sequence from={Math.max(0, Math.round(at * FPS))} layout="none">
    <Audio src={staticFile(`audio/sfx-${name}.wav`)} volume={volume} />
  </Sequence>
);

/** Whether scenes draw captions. Set once, from the composition's `captions` prop. */
export const CaptionsOn = React.createContext<boolean>(CAPTIONS);

/** Everything a scene draws stays above this line, so the caption band never covers a number. */
export const CAPTION_TOP = 940;

export type CaptionSize = "regular" | "large";
/** `large` is for a cut that plays small in a feed: bigger type, so a line holds fewer characters. */
const CAPTION_SIZES: Record<CaptionSize, { fontSize: number; bottom: number; maxChars?: number }> = {
  regular: { fontSize: 44, bottom: 38 },
  large: { fontSize: 68, bottom: 28, maxChars: 48 },
};

/** Captions: one sentence or clause at a time, each word lighting up as it is spoken. */
const Captions: React.FC<{ id: string; size: CaptionSize }> = ({ id, size }) => {
  const t = useT();
  const { fontSize, bottom, maxChars } = CAPTION_SIZES[size];
  const chunks = React.useMemo(() => captionChunks(id, maxChars), [id, maxChars]);
  const chunk = chunks.find((c, i) => t < (chunks[i + 1]?.[0].s ?? c[c.length - 1].e + 0.6));
  if (!chunk || t < chunk[0].s - 0.15 || t > chunk[chunk.length - 1].e + 0.6) return null;
  return (
    <div style={{ position: "absolute", left: 0, right: 0, bottom, display: "flex", justifyContent: "center" }}>
      <div style={{ maxWidth: 1720, background: "rgba(4, 12, 9, 0.84)", borderRadius: 14, padding: "13px 30px", fontFamily: text, fontWeight: 600, fontSize, lineHeight: 1.2, textAlign: "center" }}>
        {chunk.map((word, i) => (
          <span key={i} style={{ color: t >= word.s - 0.04 ? C.deepInk : "rgba(238,241,236,0.42)" }}>
            {word.w}{i < chunk.length - 1 ? " " : ""}
          </span>
        ))}
      </div>
    </div>
  );
};

/** Scene wrapper: eases the whole scene in and out so cuts feel like camera moves. */
export const Shell: React.FC<{ id: string; fadeIn?: boolean; fadeOut?: boolean; captionSize?: CaptionSize; children: React.ReactNode }> = ({
  id, fadeIn = true, fadeOut = true, captionSize = "regular", children,
}) => {
  const t = useT();
  const captions = React.useContext(CaptionsOn);
  const seconds = sceneSeconds(id);
  const a = fadeIn ? ease(t, 0, 0.4) : 1;
  const b = fadeOut ? 1 - ease(t, seconds - 0.3, seconds) : 1;
  return (
    <AbsoluteFill style={{ opacity: a * b, transform: `scale(${lerp(1.035, 1, a) * lerp(0.98, 1, b)})`, color: C.deepInk, fontFamily: text }}>
      {children}
      {captions ? <Captions id={id} size={captionSize} /> : null}
    </AbsoluteFill>
  );
};

/** Absolutely placed block that rises (and optionally scales) in with `show`. */
export const P: React.FC<{
  x: number; y: number; w?: number; show?: number; rise?: number; grow?: boolean; style?: React.CSSProperties; children?: React.ReactNode;
}> = ({ x, y, w, show = 1, rise = 26, grow = false, style, children }) => (
  <div
    style={{
      position: "absolute", left: x, top: y, width: w, opacity: clamp01(show),
      transform: `translateY(${(1 - Math.min(1, show)) * rise}px)${grow ? ` scale(${0.6 + 0.4 * show})` : ""}`,
      ...style,
    }}
  >
    {children}
  </div>
);

export const tagStyle: React.CSSProperties = { fontSize: 22, fontWeight: 600, letterSpacing: 3, textTransform: "uppercase" };

/** Small uppercase label that names the current chapter, top left. */
export const Chapter: React.FC<{ children: string; show?: number }> = ({ children, show = 1 }) => (
  <P x={90} y={58} show={show} rise={-14} style={{ fontSize: 25, fontWeight: 600, letterSpacing: 5, textTransform: "uppercase", color: C.deepInk2 }}>
    <span style={{ display: "inline-block", width: 34, height: 4, background: C.deepInk2, marginRight: 16, verticalAlign: "middle" }} />
    {children}
  </P>
);

/** Scene headline, under the chapter label. */
export const Headline: React.FC<{ show: number; size?: number; x?: number; y?: number; children: React.ReactNode }> = ({ show, size = 56, x = 110, y = 100, children }) => (
  <P x={x} y={y} show={show} style={{ fontFamily: display, fontWeight: 700, fontSize: size, lineHeight: 1.1, letterSpacing: "-0.02em", whiteSpace: "nowrap" }}>
    {children}
  </P>
);

/** Big figure with a line of text above or below it. */
export const Stat: React.FC<{
  x: number; y: number; show: number; value: React.ReactNode; label: React.ReactNode; color?: string; size?: number; w?: number; labelSize?: number; labelFirst?: boolean;
}> = ({ x, y, show, value, label, color = C.deepInk, size = 120, w = 520, labelSize = 30, labelFirst = false }) => (
  <P x={x} y={y} w={w} show={show} grow style={{ transformOrigin: "left center", display: "flex", flexDirection: labelFirst ? "column-reverse" : "column" }}>
    <div style={{ fontFamily: display, fontWeight: 800, fontSize: size, lineHeight: 1, color, letterSpacing: "-0.03em", whiteSpace: "nowrap" }}>{value}</div>
    <div style={{ fontSize: labelSize, lineHeight: 1.25, color: C.deepInk2, margin: "10px 0" }}>{label}</div>
  </P>
);
