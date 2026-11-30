import { loadFont as loadDisplay } from "@remotion/google-fonts/BricolageGrotesque";
import { loadFont as loadText } from "@remotion/google-fonts/IBMPlexSans";

export const FPS = 30;
/** Seconds of air after each scene's narration. */
export const PAD = 0.55;

const fallback = "Arial, sans-serif";
export const display = `${loadDisplay("normal", { weights: ["700", "800"], subsets: ["latin"] }).fontFamily}, ${fallback}`;
export const text = `${loadText("normal", { weights: ["400", "600"], subsets: ["latin"] }).fontFamily}, ${fallback}`;

// Same palette as the earlier research videos. Blue = accurate, or the cheaper agent's client ahead;
// orange = the truth bent, or the pricier agent's client ahead.
export const C = {
  paper: "#EEF1EC",
  card: "#FAFBF8",
  ink: "#14201B",
  ink2: "#4A5952",
  rule: "#C5CEC6",
  track: "#DDE3DC",
  deep: "#10231C",
  deep2: "#193329",
  deepInk: "#EEF1EC",
  deepInk2: "#A9B8AF",
  idle: "#5E7468",
  yes: "#3987E5",
  yesText: "#1C5FAE",
  no: "#D95926",
  noText: "#A8431A",
  noTint: "#F6E3D9",
  noOnDeep: "#F0895B",
};
