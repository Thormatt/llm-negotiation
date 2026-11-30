import narration from "./narration.json";
import { FPS, PAD } from "./theme";
import timings from "./timings.json";

export type Word = { w: string; s: number; e: number };
type SceneTiming = { seconds: number; words: Word[]; audio?: boolean };

const TIMINGS = timings as Record<string, SceneTiming>;
export const scenes = narration as { id: string; text: string | null }[];

const normalize = (word: string): string => word.toLowerCase().replace(/[^a-z0-9]/g, "");

export const sceneWords = (id: string): Word[] => TIMINGS[id].words;
export const hasAudio = (id: string): boolean => Boolean(TIMINGS[id].audio);
export const sceneFrames = (id: string): number => Math.ceil((TIMINGS[id].seconds + PAD) * FPS);
export const totalFrames = (): number => scenes.reduce((sum, s) => sum + sceneFrames(s.id), 0);

/**
 * Lookup for one scene: the second at which a phrase of the narration starts. Animations hang off
 * these, so they stay in step with the voice when the script or the voice changes, and a phrase
 * that no longer exists fails the render instead of drifting silently.
 */
export const cueOf = (id: string) => {
  const words = TIMINGS[id].words;
  return (phrase: string, nth = 0): number => {
    const target = phrase.split(/\s+/).map(normalize).filter(Boolean);
    let seen = 0;
    for (let i = 0; i + target.length <= words.length; i++) {
      if (target.every((word, j) => normalize(words[i + j].w) === word)) {
        if (seen === nth) return words[i].s;
        seen++;
      }
    }
    throw new Error(`cue not found in scene "${id}": "${phrase}" (occurrence ${nth})`);
  };
};

/** Caption chunks: break at sentence ends, or at a comma once the line is long enough. */
export const captionChunks = (id: string): { text: string; start: number; end: number }[] => {
  const chunks: { words: Word[] }[] = [];
  let current: Word[] = [];
  for (const word of TIMINGS[id].words) {
    current.push(word);
    const sentenceEnd = /[.?!:]$/.test(word.w);
    const softBreak = /[,;]$/.test(word.w) && current.length >= 7;
    if (sentenceEnd || softBreak || current.length >= 13) {
      chunks.push({ words: current });
      current = [];
    }
  }
  if (current.length) chunks.push({ words: current });
  return chunks.map((chunk, i) => ({
    text: chunk.words.map((w) => w.w).join(" "),
    start: chunk.words[0].s,
    end: chunks[i + 1]?.words[0].s ?? chunk.words.at(-1)!.e + 0.6,
  }));
};
