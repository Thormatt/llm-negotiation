# Will Your Agent Lie for You? (explainer video)

Remotion project, 1920×1080 at 30 fps, about 4½ minutes, voiced (ElevenLabs, George) with
captions burned in. Composition `Explainer`, output `out/will-your-agent-lie.mp4`. It follows
the form of the other research videos (Who Said It?, Whose Side Is It On?, How Does That
Sound?): a made-up client, the real replies, one dot per reply or negotiation, and the caveats.
It replaces the 78-second cut in `../video/`, which covers Study A only.

Every figure on screen comes from `src/data.json`, which `scripts/build_data.py` builds from
`../loyalty/results/` and checks against the paper's tables. Narration is in
`src/narration.json`; scenes hang their animation off phrases of it (`cueOf`), so a phrase that
no longer exists fails the render.

## Rebuild

```sh
npm install                                    # first time only
npm run data                                   # src/data.json from the results
ELEVENLABS_API_KEY=... npm run narrate         # only changed lines are billed
npm run sound                                  # music bed
npm run render                                 # uses scripts/chrome-in-process-gpu.sh
node scripts/stills.mjs end                    # one still per scene, for checking
```

`npm run estimate` writes estimated timings so a scene can be built before any voice exists.
