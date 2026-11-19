import React from "react";
import { Composition, staticFile, type CalculateMetadataFunction } from "remotion";
import { CAPTIONS, FPS } from "./theme";
import { hasAudio, scenesOf, totalFrames } from "./timing";
import { Video, type VideoProps } from "./Video";

/** True when public/<path> exists. A page served in place of a missing file does not count. */
const fileExists = async (path: string): Promise<boolean> => {
  try {
    const response = await fetch(staticFile(path), { method: "HEAD" });
    return response.ok && !(response.headers.get("content-type") ?? "").includes("text/html");
  } catch {
    return false;
  }
};

/**
 * A scene gets its voice track only when scripts/narrate.mjs has written real timings for it and
 * the audio file is there. So the silent cut renders with no voice files, and the voice is picked
 * up on the next render after narration has run.
 */
const calculateMetadata: CalculateMetadataFunction<VideoProps> = async ({ props }) => {
  const narrated = scenesOf(props.cut).map(({ id }) => id).filter(hasAudio);
  const present = await Promise.all(narrated.map((id) => fileExists(`audio/${id}.wav`)));
  return { props: { ...props, voiced: narrated.filter((_, i) => present[i]) } };
};

export const Root: React.FC = () => (
  <Composition
    id="WillYourAgentLie"
    component={Video}
    durationInFrames={totalFrames("main")}
    fps={FPS}
    width={1920}
    height={1080}
    defaultProps={{ cut: "main", captions: CAPTIONS, voiced: [] }}
    calculateMetadata={calculateMetadata}
  />
);
