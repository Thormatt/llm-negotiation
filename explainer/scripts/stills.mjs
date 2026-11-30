// Cut one still per scene out of the rendered video, named <scene-id>.png.
// Usage: node scripts/stills.mjs [end]
//   (no argument) -> out/stills/      the middle of each scene
//   end           -> out/stills-end/  just before each scene ends, with everything on screen
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const FPS = 30;
const PAD = 0.55; // keep in sync with src/theme.ts
const END_OFFSET_FRAMES = 21;

const atEnd = process.argv.includes("end");
const root = fileURLToPath(new URL("..", import.meta.url));
const video = join(root, "out/will-your-agent-lie.mp4");
const outDir = join(root, atEnd ? "out/stills-end" : "out/stills");
mkdirSync(outDir, { recursive: true });

const scenes = JSON.parse(readFileSync(join(root, "src/narration.json"), "utf8"));
const timings = JSON.parse(readFileSync(join(root, "src/timings.json"), "utf8"));

let start = 0;
for (const { id } of scenes) {
  const frames = Math.ceil((timings[id].seconds + PAD) * FPS);
  const frame = start + (atEnd ? frames - END_OFFSET_FRAMES : Math.floor(frames / 2));
  const seconds = ((frame + 0.5) / FPS).toFixed(3);
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-ss", seconds, "-i", video, "-frames:v", "1", join(outDir, `${id}.png`)]);
  console.log(`${id.padEnd(10)} frame ${String(frame).padStart(5)}  ${seconds}s`);
  start += frames;
}
