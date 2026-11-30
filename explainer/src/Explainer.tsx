import React from "react";
import { Audio, Series, staticFile } from "remotion";
import { Credits, Ending } from "./scenes/Closing";
import { Cold, Title } from "./scenes/Opening";
import { Rule, Two } from "./scenes/Rule";
import { Backfire, BendScene, Labels, Test } from "./scenes/StudyA";
import { Bigger, Fix, Smaller, Talk, Waste, Why } from "./scenes/StudyC";
import { FPS } from "./theme";
import { hasAudio, sceneFrames, scenes } from "./timing";

const COMPONENTS: Record<string, React.FC> = {
  cold: Cold,
  title: Title,
  rule: Rule,
  two: Two,
  test: Test,
  bend: BendScene,
  backfire: Backfire,
  labels: Labels,
  bigger: Bigger,
  talk: Talk,
  smaller: Smaller,
  why: Why,
  fix: Fix,
  waste: Waste,
  ending: Ending,
  credits: Credits,
};

/** The music bed is generated and levelled under the voice by scripts/sound.py. */
const hasMusic = scenes.some(({ id }) => hasAudio(id));

export const Explainer: React.FC = () => (
  <>
    {hasMusic ? <Audio src={staticFile("audio/music.wav")} /> : null}
    <Series>
      {scenes.map(({ id }) => {
        const Component = COMPONENTS[id];
        return (
          <Series.Sequence key={id} durationInFrames={sceneFrames(id)} premountFor={FPS}>
            {hasAudio(id) ? <Audio src={staticFile(`audio/${id}.wav`)} /> : null}
            <Component />
          </Series.Sequence>
        );
      })}
    </Series>
  </>
);
