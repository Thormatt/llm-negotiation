import React from "react";
import { AbsoluteFill, Audio, Series, staticFile, useCurrentFrame } from "remotion";
import { CaptionsOn } from "./kit";
import { Hook, Rule, Setup, Title } from "./scenes1";
import { Backfire, Bend, Close, Credits, Labels } from "./scenes2";
import { C, FPS } from "./theme";
import { sceneFrames, scenesOf, totalFrames, type Cut } from "./timing";

/**
 * `cut` is which video plays: Root sets it once per composition. `captions` is the captions switch.
 * `voiced` is filled in by Root: the scenes whose voice file exists.
 */
export type VideoProps = { cut: Cut; captions: boolean; voiced: string[] };

const SCENES: Record<string, React.FC> = {
  hook: Hook, title: Title, rule: Rule, setup: Setup, bend: Bend, backfire: Backfire, labels: Labels, close: Close, credits: Credits,
};
/** Each cut has its own bed from scripts/sound.py, because the moods follow that cut's scenes. */
const MUSIC: Record<Cut, string> = { main: "audio/music.wav", short: "audio/music.wav" };

/** Slow-moving light and a faint dot grid behind every scene, so cuts never land on flat color. */
const Backdrop: React.FC = () => {
  const a = useCurrentFrame() / FPS;
  return (
    <AbsoluteFill
      style={{
        background: [
          `radial-gradient(1300px 760px at ${50 + Math.sin(a * 0.11) * 18}% ${36 + Math.cos(a * 0.09) * 10}%, #1F4737 0%, transparent 66%)`,
          `radial-gradient(1000px 640px at ${72 + Math.cos(a * 0.07) * 18}% 92%, #17382C 0%, transparent 62%)`,
          "#0B1913",
        ].join(", "),
      }}
    >
      <AbsoluteFill style={{ backgroundImage: "radial-gradient(rgba(238,241,236,0.05) 1.6px, transparent 1.6px)", backgroundSize: "46px 46px", backgroundPosition: `${a * 4}px ${a * 2.5}px` }} />
      <AbsoluteFill style={{ background: "radial-gradient(ellipse at center, transparent 56%, rgba(0,0,0,0.5) 100%)" }} />
    </AbsoluteFill>
  );
};

const ProgressBar: React.FC<{ frames: number }> = ({ frames }) => (
  <div style={{ position: "absolute", left: 0, bottom: 0, height: 5, width: `${(useCurrentFrame() / frames) * 100}%`, background: C.deepInk, opacity: 0.7 }} />
);

export const Video: React.FC<VideoProps> = ({ cut, captions, voiced }) => (
  <CaptionsOn.Provider value={captions}>
    <AbsoluteFill style={{ background: C.deep }}>
      <Backdrop />
      <Series>
        {scenesOf(cut).map(({ id }) => {
          const Scene = SCENES[id];
          return (
            <Series.Sequence key={id} durationInFrames={sceneFrames(id)} premountFor={FPS}>
              <Scene />
              {voiced.includes(id) ? <Audio src={staticFile(`audio/${id}.wav`)} /> : null}
            </Series.Sequence>
          );
        })}
      </Series>
      <Audio src={staticFile(MUSIC[cut])} />
      <ProgressBar frames={totalFrames(cut)} />
    </AbsoluteFill>
  </CaptionsOn.Provider>
);
