// Write src/timings.json with estimated word timings, so the video can be built and reviewed
// before any voice exists. scripts/narrate.mjs later replaces the file with the real timings.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const scenes = JSON.parse(readFileSync(`${root}src/narration.json`, "utf8"));
const SECONDS_PER_CHAR = 0.05;
const round = (n) => Math.round(n * 1000) / 1000;

const timings = {};
for (const { id, text, seconds } of scenes) {
  if (text == null) { timings[id] = { seconds, words: [], audio: false }; continue; }
  let t = 0.35;
  const words = text.split(/\s+/).map((w) => {
    const s = t;
    t += 0.07 + w.length * SECONDS_PER_CHAR;
    const e = t;
    t += /[.?!:]$/.test(w) ? 0.42 : /[,;]$/.test(w) ? 0.18 : 0.04;
    return { w, s: round(s), e: round(e) };
  });
  timings[id] = { seconds: round(words.at(-1).e + 0.3), words, audio: false };
}
writeFileSync(`${root}src/timings.json`, JSON.stringify(timings) + "\n");
const total = Object.values(timings).reduce((sum, x) => sum + x.seconds, 0);
console.log(`estimated ${total.toFixed(1)}s of narration across ${scenes.length} scenes`);
