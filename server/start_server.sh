#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/vendor/OpenFrontIO"
echo "Starting self-hosted FrontWars/OpenFront multiplayer server + browser UI..."
echo "  Browser UI:   http://localhost:9000"
echo "  Master API:   http://localhost:3000"
echo "  Workers:      ws://localhost:3001 (w0), ws://localhost:3002 (w1)"
echo ""
echo "Create a Private Lobby in the browser, set Win Threshold to 72% for FrontWars rules,"
echo "copy the invite code, and run:  ./server/join_ai.sh <INVITE_CODE>"
exec npm run dev
