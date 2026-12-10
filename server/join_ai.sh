#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <INVITE_CODE> [AI_NAME] [extra join_lobby.ts flags, e.g. --host 192.168.1.10]" >&2
  exit 1
fi
CODE="$1"
NAME="${2:-OscarAI}"
shift
if [[ $# -ge 1 ]]; then
  shift
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$(uname -s 2>/dev/null || echo "")" in
  MINGW*|MSYS*|CYGWIN*) RUST_BIN="$ROOT/target/release/front-live-client.exe" ;;
  *) RUST_BIN="$ROOT/target/release/front-live-client" ;;
esac
if [[ ! -x "$RUST_BIN" ]]; then
  echo "Building front-live-client release binary..."
  (cd "$ROOT" && cargo build --release -p front-live-client)
fi
RULESET="${RULESET:-frontwars}"
if [[ "$RULESET" == "openfront" && -f "$ROOT/weights/strategy_net_openfront.fwai" ]]; then
  STRATEGY_WEIGHTS="$ROOT/weights/strategy_net_openfront.fwai"
else
  STRATEGY_WEIGHTS="$ROOT/weights/strategy_net.fwai"
fi
cd "$ROOT/vendor/OpenFrontIO"
exec npx tsx "$ROOT/server/join_lobby.ts" \
  --code "$CODE" \
  --name "$NAME" \
  --ruleset "$RULESET" \
  --start-weights "$ROOT/weights/start_net.fwai" \
  --strategy-weights "$STRATEGY_WEIGHTS" \
  --rust-bin "$RUST_BIN" \
  "$@"
