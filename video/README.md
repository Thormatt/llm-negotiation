# Will Your Agent Lie for You? (explainer video)

Remotion project, 1920×1080 at 30 fps, about 78 seconds, voiced (ElevenLabs, George) with
captions on. Composition `WillYourAgentLie`, output `out/will-your-agent-lie.mp4`.

The pipeline is the one from the earlier research videos: narration text in
`src/narration.json`, real word timings in `src/timings.json`, and scenes that hang their
animation off phrases of the narration (`cueOf`). Every figure on screen comes from the paper
(`../workshops/aaai27-loyal-agents/main.tex`) and the analysis outputs in `../loyalty/results/`.

## Rebuild

```sh
npm install                                                  # first time only
ELEVENLABS_API_KEY=... node scripts/narrate.mjs              # only changed lines are billed
uv run --no-project --with numpy python scripts/sound.py     # music bed and effects
npm run render:inprocess-gpu                                 # the plain render may draw no frames
node scripts/stills.mjs end                                  # one still per scene, for checking
```

`node scripts/estimate-timings.mjs` writes estimated timings for scenes with no voice yet, so a
scene can be built and reviewed silent first.
