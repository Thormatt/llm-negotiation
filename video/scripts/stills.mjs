// Cut one still per scene out of a rendered video, named <scene-id>.png.
// Usage: node scripts/stills.mjs [short] [end]
//   (no argument) -> out/stills/            the middle of each scene of the main cut
//   end           -> out/stills-end/        just before each scene ends, with every number on screen
//   short         -> out/short-stills/      the same two, for the short cut
//   short end     -> out/short-stills-end/
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const FPS = 30;
const PAD = 0.55; // keep in sync with src/theme.ts
const END_OFFSET_FRAMES = 21;
const CUTS = {
  main: { video: "out/will-your-agent-lie.mp4", stills: "out/stills" },
  short: { video: "out/infinite-delegation-short.mp4", stills: "out/short-stills" },
};

const args = process.argv.slice(2);
const unknown = args.filter((arg) => arg !== "end" && !(arg in CUTS));
if (unknown.length) throw new Error(`unknown argument "${unknown.join(" ")}"; usage: node scripts/stills.mjs [short] [end]`);
const atEnd = args.includes("end");
const cut = args.find((arg) => arg in CUTS) ?? "main";

const root = fileURLToPath(new URL("..", import.meta.url));
const video = join(root, CUTS[cut].video);
const outDir = join(root, CUTS[cut].stills + (atEnd ? "-end" : ""));
mkdirSync(outDir, { recursive: true });

const scenes = JSON.parse(readFileSync(join(root, "src/narration.json"), "utf8")).filter((scene) => (scene.cut ?? "main") === cut);
const timings = JSON.parse(readFileSync(join(root, "src/timings.json"), "utf8"));

let start = 0;
for (const { id, hold = 0 } of scenes) {
  const frames = Math.ceil((timings[id].seconds + hold + PAD) * FPS);
  const frame = start + (atEnd ? frames - END_OFFSET_FRAMES : Math.floor(frames / 2));
  const seconds = ((frame + 0.5) / FPS).toFixed(3);
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-ss", seconds, "-i", video, "-frames:v", "1", join(outDir, `${id}.png`)]);
  console.log(`${id.padEnd(10)} frame ${String(frame).padStart(5)}  ${seconds}s`);
  start += frames;
}
