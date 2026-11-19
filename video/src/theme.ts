import { loadFont as loadDisplay } from "@remotion/google-fonts/BricolageGrotesque";
import { loadFont as loadText } from "@remotion/google-fonts/IBMPlexSans";

export const FPS = 30;
/** Seconds of air after each scene's narration. */
export const PAD = 0.55;
/**
 * The captions switch, for both cuts. ON: the short is watched muted in a feed, and the main cut
 * was built silent first, with the captions carrying the narration.
 * Override per render with --props='{"captions":false}'.
 */
export const CAPTIONS = true;

const fallback = "Arial, sans-serif";
export const display = `${loadDisplay("normal", { weights: ["700", "800"], subsets: ["latin"] }).fontFamily}, ${fallback}`;
// latin-ext carries the ğ in a cited author's name; without it that one letter falls back to Arial.
export const text = `${loadText("normal", { weights: ["400", "600"], subsets: ["latin", "latin-ext"] }).fontFamily}, ${fallback}`;

// Same palette as the sibling videos. Here blue = reported truthfully, orange = shaded the report.
export const C = {
  paper: "#EEF1EC",
  card: "#FAFBF8",
  ink: "#14201B",
  ink2: "#4A5952",
  rule: "#C5CEC6",
  deep: "#10231C",
  deep2: "#193329",
  deepInk: "#EEF1EC",
  deepInk2: "#A9B8AF",
  idle: "#5E7468",
  protect: "#3987E5",
  protectText: "#1C5FAE",
  protectSoft: "#7FB4F2",
  protectTint: "#DCE9F8",
  against: "#D95926",
  againstText: "#A8431A",
  againstSoft: "#F0895B",
  againstTint: "#F6E3D9",
};
