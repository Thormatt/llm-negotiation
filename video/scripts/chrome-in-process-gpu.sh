#!/bin/sh
# Remotion's own headless browser, started with its GPU thread inside the browser process.
# Use it when a render stops at "Waiting for root component to load": on this machine the
# browser's separate GPU process produced no animation frames, so every render timed out.
#   npx remotion render ... --browser-executable=scripts/chrome-in-process-gpu.sh
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for BROWSER in "$ROOT"/node_modules/.remotion/chrome-headless-shell/*/chrome-headless-shell-*/chrome-headless-shell; do
  [ -x "$BROWSER" ] && exec "$BROWSER" --in-process-gpu "$@"
done
echo "Remotion's headless browser is not installed yet; run: npx remotion browser ensure" >&2
exit 1
