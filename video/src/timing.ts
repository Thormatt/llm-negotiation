import narration from "./narration.json";
import { FPS, PAD } from "./theme";
import timings from "./timings.json";

export type Word = { w: string; s: number; e: number };
/** The videos cut from the one narration list. A scene that names no cut belongs to the main one. */
export type Cut = "main" | "short";
type Scene = { id: string; text: string | null; cut?: Cut; hold?: number };
type SceneTiming = { seconds: number; words: Word[]; audio?: boolean };

const TIMINGS = timings as Record<string, SceneTiming>;
const SCENES = narration as Scene[];
/**
 * Extra seconds a scene stays up after its narration. The short lands its figures on the last
 * words of a scene, and a muted viewer needs a moment to read them before the cut.
 */
const HOLD: Record<string, number> = Object.fromEntries(SCENES.map((scene) => [scene.id, scene.hold ?? 0]));

const normalize = (word: string): string => word.toLowerCase().replace(/[^a-z0-9]/g, "");

export const scenesOf = (cut: Cut): Scene[] => SCENES.filter((scene) => (scene.cut ?? "main") === cut);
export const sceneWords = (id: string): Word[] => TIMINGS[id].words;
/** True once scripts/narrate.mjs has written real timings for this scene (estimates say false). */
export const hasAudio = (id: string): boolean => Boolean(TIMINGS[id].audio);
export const sceneFrames = (id: string): number => Math.ceil((TIMINGS[id].seconds + HOLD[id] + PAD) * FPS);
export const totalFrames = (cut: Cut): number => scenesOf(cut).reduce((sum, scene) => sum + sceneFrames(scene.id), 0);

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

/** Longest caption that still fits on one line at the regular caption size. */
const CAPTION_CHARS = 58;
const lengthOf = (words: Word[]): number => words.reduce((sum, word) => sum + word.w.length + 1, -1);

/** Split a run of words wherever `isBreak` says a word ends a unit. */
const splitAfter = (words: Word[], isBreak: (word: Word) => boolean): Word[][] => {
  const parts: Word[][] = [];
  let current: Word[] = [];
  for (const word of words) {
    current.push(word);
    if (isBreak(word)) {
      parts.push(current);
      current = [];
    }
  }
  if (current.length) parts.push(current);
  return parts;
};

/** Cut an over-long clause into roughly equal pieces at word boundaries. */
const splitEvenly = (words: Word[], maxChars: number): Word[][] => {
  const pieces = Math.ceil(lengthOf(words) / maxChars);
  const target = lengthOf(words) / pieces;
  const parts: Word[][] = [];
  let current: Word[] = [];
  for (const word of words) {
    current.push(word);
    if (lengthOf(current) >= target && parts.length < pieces - 1) {
      parts.push(current);
      current = [];
    }
  }
  if (current.length) parts.push(current);
  return parts;
};

/**
 * Caption chunks: one sentence at a time, or one clause at a time when the sentence is too long
 * for a single line of `maxChars`. Short neighbouring clauses are kept together.
 */
export const captionChunks = (id: string, maxChars = CAPTION_CHARS): Word[][] =>
  splitAfter(TIMINGS[id].words, (word) => /[.?!:]$/.test(word.w)).flatMap((sentence) => {
    if (lengthOf(sentence) <= maxChars) return [sentence];
    const merged: Word[][] = [];
    for (const clause of splitAfter(sentence, (word) => /[,;]$/.test(word.w))) {
      const last = merged[merged.length - 1];
      if (last && lengthOf(last) + 1 + lengthOf(clause) <= maxChars) last.push(...clause);
      else merged.push([...clause]);
    }
    return merged.flatMap((clause) => (lengthOf(clause) <= maxChars ? [clause] : splitEvenly(clause, maxChars)));
  });
