// Write estimated word timings into src/timings.json, so a video can be built and reviewed before
// any voice exists. Scenes that already have real timings from scripts/narrate.mjs (audio: true)
// are left as they are, so running this after narration never throws a voice timing away.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const file = `${root}src/timings.json`;
const scenes = JSON.parse(readFileSync(`${root}src/narration.json`, "utf8"));
const existing = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : {};
const SECONDS_PER_CHAR = 0.05;
const round = (n) => Math.round(n * 1000) / 1000;

const estimate = (text) => {
  let t = 0.35;
  const words = text.split(/\s+/).map((w) => {
    const s = t;
    t += 0.07 + w.length * SECONDS_PER_CHAR;
    const e = t;
    t += /[.?!:]$/.test(w) ? 0.42 : /[,;]$/.test(w) ? 0.18 : 0.04;
    return { w, s: round(s), e: round(e) };
  });
  return { seconds: round(words.at(-1).e + 0.3), words, audio: false };
};

const timings = {};
const estimated = [];
const voiced = [];
for (const { id, text, seconds } of scenes) {
  if (text == null) { timings[id] = { seconds, words: [], audio: false }; continue; }
  if (existing[id]?.audio) { timings[id] = existing[id]; voiced.push(id); continue; }
  timings[id] = estimate(text);
  estimated.push(id);
}
writeFileSync(file, JSON.stringify(timings) + "\n");
const total = Object.values(timings).reduce((sum, x) => sum + x.seconds, 0);
console.log(`${total.toFixed(1)}s across ${scenes.length} scenes; estimated ${estimated.length}: ${estimated.join(", ") || "none"}`);
if (voiced.length) console.log(`kept the real voice timings of: ${voiced.join(", ")}`);
