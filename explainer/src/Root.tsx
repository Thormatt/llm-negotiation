import React from "react";
import { Composition } from "remotion";
import { Explainer } from "./Explainer";
import { FPS } from "./theme";
import { totalFrames } from "./timing";

export const Root: React.FC = () => (
  <Composition id="Explainer" component={Explainer} durationInFrames={totalFrames()} fps={FPS} width={1920} height={1080} />
);
