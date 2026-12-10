#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OF_DIR="$ROOT/vendor/OpenFrontIO"
PORT=8080
RULESET="frontwars"
TUNNEL_MODE="cloudflare"
PID_FILE="/tmp/oscar-play.pids"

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

# Clean up any orphaned processes from an earlier crashed/interrupted play.sh run
if [[ -f "$PID_FILE" ]]; then
  while read -r old_pid; do
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      kill "$old_pid" 2>/dev/null || true
    fi
  done < "$PID_FILE"
  rm -f "$PID_FILE"
  sleep 0.5
fi
pkill -f "[s]erver/gateway.ts.*--port $PORT" 2>/dev/null || true

PIDS=()
record_pid() {
  PIDS+=("$1")
  echo "$1" >> "$PID_FILE"
}

cleanup() {
  echo ""
  echo "Shutting down Oscar-AI server, gateway, and tunnel..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  # Also stop any child workers spawned by Server.ts / active AIs
  pkill -P $$ 2>/dev/null || true
  rm -f "$PID_FILE"
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM
rm -f "$PID_FILE"

# 1. Always ensure pure-Rust live-client binary is synced with latest pulled code (~0.2s if cached)
echo "[1/4] Checking pure-Rust Oscar-AI client binary..."
(cd "$ROOT" && cargo build --release -p front-live-client --quiet)

# 2. Ensure vendor/OpenFrontIO exists, apply opt-in FrontWars ruleset patch, and build web bundle if needed
if [[ ! -d "$OF_DIR/node_modules" ]]; then
  echo "[2/4] Bootstrapping vendor/OpenFrontIO (one-time setup)..."
  mkdir -p "$ROOT/vendor"
  if [[ ! -d "$OF_DIR/.git" ]]; then
    git clone --depth 1 https://github.com/openfrontio/OpenFrontIO.git "$OF_DIR"
  fi
  (cd "$OF_DIR" && npm ci --ignore-scripts --engine-strict=false)
fi

PATCH_OUT="$(cd "$OF_DIR" && npx tsx "$ROOT/server/apply_frontwars_rules.ts")"
echo "$PATCH_OUT"
CFG_TS="$OF_DIR/packages/engine-lib/src/configuration/Config.ts"
ENG_TS="$OF_DIR/packages/engine/src/configuration/EngineConfig.ts"
if [[ ! -f "$OF_DIR/static/index.html" ]] \
   || echo "$PATCH_OUT" | grep -qE "Patched |Applied " \
   || [[ "$CFG_TS" -nt "$OF_DIR/static/index.html" ]] \
   || [[ "$ENG_TS" -nt "$OF_DIR/static/index.html" ]]; then
  echo "[2/4] Building single-origin browser client bundle (~15s)..."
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
record_pid "$!"

SERVER_OK=0
for _ in $(seq 1 60); do
  if curl -sf http://127.0.0.1:3000/api/health >/dev/null 2>&1; then
    SERVER_OK=1
    break
  fi
  sleep 0.5
done
if [[ "$SERVER_OK" != "1" ]]; then
  echo "ERROR: Multiplayer server failed to start on :3000. Tail of /tmp/oscar-server.log:"
  tail -n 30 /tmp/oscar-server.log || true
  exit 1
fi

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
record_pid "$!"

GW_OK=0
for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/oscar-ai/status" >/dev/null 2>&1; then
    GW_OK=1
    break
  fi
  sleep 0.25
done
if [[ "$GW_OK" != "1" ]]; then
  echo "ERROR: Gateway failed to start on :$PORT. Tail of /tmp/oscar-gateway.log:"
  tail -n 30 /tmp/oscar-gateway.log || true
  exit 1
fi

PUBLIC_URL="http://localhost:$PORT"
if [[ "$TUNNEL_MODE" == "cloudflare" ]]; then
  echo "[4/4] Opening instant free HTTPS tunnel (zero domain / zero account)..."
  CF_LOG="/tmp/oscar-cloudflared.log"
  rm -f "$CF_LOG"
  if command -v cloudflared >/dev/null 2>&1; then
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$CF_LOG" 2>&1 &
    record_pid "$!"
  elif command -v nix >/dev/null 2>&1; then
    nix run --extra-experimental-features "nix-command flakes" nixpkgs#cloudflared -- \
      tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$CF_LOG" 2>&1 &
    record_pid "$!"
  else
    echo "Warning: cloudflared & nix not found — falling back to local URL."
    TUNNEL_MODE="local"
  fi

  if [[ "$TUNNEL_MODE" == "cloudflare" ]]; then
    for _ in $(seq 1 80); do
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
      echo "  Tunnel connected! Waiting for global DNS propagation..."
      CF_HOST="${PUBLIC_URL#https://}"
      sleep 5
      # Probe public 1.1.1.1 DNS directly (avoids poisoning local DNS caches with negative NXDOMAIN)
      if command -v dig >/dev/null 2>&1; then
        for _ in $(seq 1 10); do
          if [[ -n "$(dig +short @1.1.1.1 "$CF_HOST" 2>/dev/null || true)" ]]; then
            break
          fi
          sleep 1
        done
      fi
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

if [[ "$PUBLIC_URL" == https://* ]]; then
  curl -sf -X POST "http://127.0.0.1:$PORT/oscar-ai/public-url" \
    -H "Content-Type: application/json" \
    -d "{\"url\":\"$PUBLIC_URL\"}" >/dev/null 2>&1 || true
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
