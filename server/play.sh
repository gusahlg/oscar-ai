#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OF_DIR="$ROOT/vendor/OpenFrontIO"
PORT=8080
RULESET="frontwars"
TUNNEL_MODE="cloudflare"

for arg in "$@"; do
  case "$arg" in
    --openfront) RULESET="openfront" ;;
    --frontwars) RULESET="frontwars" ;;
    --local) TUNNEL_MODE="local" ;;
    --tailscale) TUNNEL_MODE="tailscale" ;;
    --port=*) PORT="${arg#*=}" ;;
    -h|--help)
      echo "Usage: $0 [--frontwars|--openfront] [--local|--tailscale] [--port=8080]"
      echo ""
      echo "One-command multiplayer launcher for playing with friends against Oscar-AI:"
      echo "  • Boots the private server with FrontWars.io rules (72% win, separate Port/Factory pools, 35M MIRV, 70-tile SAM)"
      echo "  • Opens a free, zero-domain, zero-account HTTPS link via Cloudflare Quick Tunnel (your friends click ONE link!)"
      echo "  • Adds a floating '🤖 Oscar-AI' button inside your browser lobby so adding 1+ AIs takes 1 click"
      exit 0
      ;;
  esac
done

PIDS=()
cleanup() {
  echo ""
  echo "Shutting down Oscar-AI server, gateway, and tunnel..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 1. Ensure Rust live-client binary is built
if [[ ! -x "$ROOT/target/release/front-live-client" ]]; then
  echo "[1/4] Building pure-Rust Oscar-AI client binary..."
  (cd "$ROOT" && cargo build --release -p front-live-client)
fi

# 2. Ensure opt-in FrontWars ruleset patch & production web bundle exist
(cd "$OF_DIR" && npx tsx "$ROOT/server/apply_frontwars_rules.ts")
if [[ ! -f "$OF_DIR/static/index.html" ]]; then
  echo "[2/4] Building single-origin browser client bundle (one-time ~15s)..."
  (cd "$OF_DIR" && npm run build-prod)
fi

# 3. Start OpenFrontIO Master (:3000) + Workers (:3001, :3002)
FW_FLAG=0
if [[ "$RULESET" == "frontwars" ]]; then
  FW_FLAG=1
fi

echo "[3/4] Starting multiplayer cluster (ruleset=$RULESET)..."
(
  cd "$OF_DIR"
  FRONTWARS_RULES="$FW_FLAG" \
  GAME_ENV=dev \
  TURNSTILE_SITE_KEY=1x00000000000000000000AA \
  API_KEY=WARNING_DEV_API_KEY_DO_NOT_USE_IN_PRODUCTION \
  ADMIN_BOT_API_KEY=WARNING_DEV_ADMIN_BOT_KEY_DO_NOT_USE_IN_PRODUCTION \
  DOMAIN=localhost \
  GIT_COMMIT=DEV \
  npx tsx src/server/Server.ts
) > /tmp/oscar-server.log 2>&1 &
PIDS+=($!)

for _ in $(seq 1 40); do
  if curl -sf http://127.0.0.1:3000/api/health >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

# 4. Start Single-Port Gateway + In-Browser Oscar-AI Controller
(
  cd "$OF_DIR"
  npx tsx "$ROOT/server/gateway.ts" \
    --port "$PORT" \
    --master-port 3000 \
    --base-worker-port 3001 \
    --num-workers 2 \
    --ruleset "$RULESET"
) > /tmp/oscar-gateway.log 2>&1 &
PIDS+=($!)
sleep 1

PUBLIC_URL="http://localhost:$PORT"
if [[ "$TUNNEL_MODE" == "cloudflare" ]]; then
  echo "[4/4] Opening instant free HTTPS tunnel (zero domain / zero account)..."
  CF_LOG="/tmp/oscar-cloudflared.log"
  rm -f "$CF_LOG"
  if command -v cloudflared >/dev/null 2>&1; then
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$CF_LOG" 2>&1 &
    PIDS+=($!)
  elif command -v nix >/dev/null 2>&1; then
    nix run --extra-experimental-features "nix-command flakes" nixpkgs#cloudflared -- \
      tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$CF_LOG" 2>&1 &
    PIDS+=($!)
  else
    echo "Warning: cloudflared & nix not found — falling back to local LAN URL."
    TUNNEL_MODE="local"
  fi

  if [[ "$TUNNEL_MODE" == "cloudflare" ]]; then
    for _ in $(seq 1 60); do
      if grep -q "Registered tunnel connection" "$CF_LOG" 2>/dev/null; then
        FOUND=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$CF_LOG" 2>/dev/null | head -n1 || true)
        if [[ -n "$FOUND" ]]; then
          PUBLIC_URL="$FOUND"
          break
        fi
      fi
      sleep 0.5
    done
    if [[ "$PUBLIC_URL" == https://* ]]; then
      echo "  Tunnel connected! Waiting 5s for global DNS propagation..."
      sleep 5
    fi
  fi
elif [[ "$TUNNEL_MODE" == "tailscale" ]]; then
  echo "[4/4] Exposing port $PORT via Tailscale Funnel..."
  tailscale funnel --bg "$PORT" || true
  TS_HOST=$(tailscale status --json 2>/dev/null | node -e 'const d=JSON.parse(require("fs").readFileSync(0,"utf8")); console.log((d.Self?.DNSName||"").replace(/\.$/,""));' || true)
  if [[ -n "$TS_HOST" ]]; then
    PUBLIC_URL="https://$TS_HOST"
  fi
fi

echo ""
echo "========================================================================"
echo "  OSCAR-AI PRIVATE MULTIPLAYER SERVER IS LIVE!  (Ruleset: $RULESET)"
echo "========================================================================"
echo ""
echo "  Public Link (send to friends — zero installs, works in any browser):"
echo "    $PUBLIC_URL"
echo ""
echo "  Local Link:"
echo "    http://localhost:$PORT"
echo ""
echo "  How to play (10 seconds):"
echo "    1. Open the link above -> click 'Create Lobby' & pick any map"
echo "    2. Click '🤖 Oscar-AI' (bottom-right) -> click '+ Add Oscar-AI'"
echo "    3. Click '📋 Copy Friend Link' & paste it in Discord for your friends"
echo "    4. Press Start Game!"
echo ""
echo "  (Press Ctrl+C here when finished to cleanly stop server + tunnel)"
echo "========================================================================"
echo ""
tail -f /tmp/oscar-gateway.log
