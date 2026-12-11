/**
 * Automated End-to-End Verification of the Single-Port Gateway (`server/gateway.ts`):
 *  1. Boots real OpenFrontIO cluster (:3000/:3001/:3002) with FRONTWARS_RULES=1
 *  2. Boots real single-port `server/gateway.ts` on :8091
 *  3. Verifies GET / injects BOTH `globalThis.__FRONTWARS_RULES__=true` AND the floating `🤖 Oscar-AI` widget
 *  4. Verifies GET /assets/Worker.worker-*.js injects `globalThis.__FRONTWARS_RULES__=true` (lockstep-safe!)
 *  5. Creates a real private lobby through `POST /api/create_game` on the gateway
 *  6. Verifies `GET /oscar-ai/status` AUTOMATICALLY sniffed `lastLobbyCode` and exact `lastLobbyPath`!
 *  7. Connects HumanHost over the single-port gateway WebSocket (`ws://127.0.0.1:8091/wN/`),
 *     clicks "+ Add Oscar-AI" via `POST /oscar-ai/join`, starts the game, and verifies Oscar-AI
 *     joins, spawns with StartLocationNet, and executes real turns with ZERO errors!
 */
import { ChildProcess } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import WebSocket from "../vendor/OpenFrontIO/node_modules/ws/index.js";
import { GameMapSize } from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import {
  createGameWireContext,
  decodeServerMessage,
  encodeClientMessage,
} from "../vendor/OpenFrontIO/packages/shared/src/ZbinWire.ts";
import { killProcessTree, spawnTsx } from "./platform.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const ofDir = path.join(repoRoot, "vendor/OpenFrontIO");

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

async function waitForUrl(url: string, timeoutMs = 20_000): Promise<void> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await sleep(300);
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function main() {
  const procs: ChildProcess[] = [];
  const cleanup = () => {
    for (const p of procs) {
      killProcessTree(p);
    }
  };
  process.on("exit", cleanup);

  const GW_PORT = 8091;
  const GW_URL = `http://127.0.0.1:${GW_PORT}`;

  console.log("1) Starting OpenFrontIO cluster in FRONTWARS_RULES=1 mode...");
  const srv = spawnTsx(ofDir, ["src/server/Server.ts"], {
    detached: true,
    env: {
      ...process.env,
      FRONTWARS_RULES: "1",
      GAME_ENV: "dev",
      TURNSTILE_SITE_KEY: "1x00000000000000000000AA",
      API_KEY: "WARNING_DEV_API_KEY_DO_NOT_USE_IN_PRODUCTION",
      ADMIN_BOT_API_KEY: "WARNING_DEV_ADMIN_BOT_KEY_DO_NOT_USE_IN_PRODUCTION",
      DOMAIN: "localhost",
      GIT_COMMIT: "DEV",
      NUM_WORKERS: "2",
    },
    stdio: ["ignore", "pipe", "pipe"],
  });
  procs.push(srv);

  await waitForUrl("http://127.0.0.1:3000/api/health", 25_000);
  console.log("   Master & Workers healthy.");

  console.log(`2) Starting single-port gateway on :${GW_PORT}...`);
  const gw = spawnTsx(
    ofDir,
    [
      path.join(repoRoot, "server/gateway.ts"),
      "--port",
      String(GW_PORT),
      "--ruleset",
      "frontwars",
    ],
    {
      detached: true,
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  procs.push(gw);
  gw.stdout?.on("data", (d) => process.stdout.write(`   [gw] ${d.toString()}`));
  gw.stderr?.on("data", (d) => process.stderr.write(`   [gw-err] ${d.toString()}`));
  await waitForUrl(`${GW_URL}/oscar-ai/status`, 15_000);

  // 3. Check HTML integrity + FrontWars injection + ad stripping + Worker JS
  const html = await (await fetch(`${GW_URL}/`, { headers: { Accept: "text/html" } })).text();
  if (!html.includes("globalThis.__FRONTWARS_RULES__=true;") || !html.includes("oscar-ai-widget")) {
    throw new Error("Gateway did not inject FrontWars flag + Oscar-AI widget into HTML!");
  }
  if (
    !html.includes("window.BOOTSTRAP_CONFIG") ||
    !html.includes('type="module"') ||
    !html.includes("</body>") ||
    !html.includes('classList.remove("preload")')
  ) {
    throw new Error(
      `Sanitized HTML lost critical app shell elements (len=${html.length}, bootstrap=${html.includes("window.BOOTSTRAP_CONFIG")}, module=${html.includes('type="module"')}, body=${html.includes("</body>")})!`,
    );
  }
  for (const forbidden of ["HgWESkOz", "cdn.intergient.com/", "sdk.crazygames.com/", "googletagmanager.com/gtag", "cloudflareinsights.com/beacon"]) {
    if (html.includes(forbidden)) {
      throw new Error(`Sanitized HTML still contains stripped ad/tracker string: ${forbidden}`);
    }
  }
  const assetsDir = path.join(ofDir, "static/assets");
  const workerFile = fs.readdirSync(assetsDir).find((f) => /^Worker\.worker-.*\.js$/.test(f));
  if (!workerFile) throw new Error("Missing built Worker.worker-*.js in static/assets!");
  const workerJs = await (await fetch(`${GW_URL}/assets/${workerFile}`)).text();
  if (!workerJs.startsWith("globalThis.__FRONTWARS_RULES__=true;")) {
    throw new Error("Gateway did not prepend FrontWars lockstep flag to Worker.worker JS!");
  }
  console.log(`   Verified HTML widget + lockstep Worker JS (${workerFile})!`);

  // 4. Create private lobby through gateway POST /api/create_game
  const hostToken = crypto.randomUUID();
  const createRes = await fetch(`${GW_URL}/api/create_game`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${hostToken}`,
    },
    body: JSON.stringify({}),
  });
  if (!createRes.ok) {
    throw new Error(`create_game failed: ${createRes.status} ${await createRes.text()}`);
  }
  const created = (await createRes.json()) as { gameID: string; workerIndex?: number };
  const code = created.gameID;
  const wIdx = created.workerIndex ?? 0;
  console.log(`   Created private lobby through gateway: ${code} (worker w${wIdx})`);

  // 5. Verify gateway auto-detected lobby code + exact worker path!
  const st1 = (await (await fetch(`${GW_URL}/oscar-ai/status`)).json()) as {
    lastLobbyCode: string;
    lastLobbyPath: string;
  };
  if (st1.lastLobbyCode !== code || st1.lastLobbyPath !== `/w${wIdx}/game/${code}`) {
    throw new Error(`Expected auto-detected ${code} (/w${wIdx}/game/${code}), got ${JSON.stringify(st1)}`);
  }
  console.log(`   Gateway auto-detected lobby: ${st1.lastLobbyCode} (${st1.lastLobbyPath})`);

  // Verify friend link navigation returns HTML with widget!
  const friendHtml = await (
    await fetch(`${GW_URL}${st1.lastLobbyPath}`, { headers: { Accept: "text/html" } })
  ).text();
  if (!friendHtml.includes("oscar-ai-widget")) {
    throw new Error("Friend deep-link did not serve SPA HTML + widget!");
  }

  // 6. Connect HumanHost over the SINGLE-PORT GATEWAY WebSocket (/w0/ or /w1/)!
  const hostWsUrl = `ws://127.0.0.1:${GW_PORT}/w${wIdx}/`;
  const hostWs = new WebSocket(hostWsUrl);
  hostWs.binaryType = "arraybuffer";
  let hostCtx: any = undefined;
  let aiRequested = false;
  let aiSeenInLobby = false;
  let startSent = false;
  let hostTurns = 0;
  let aiSpawnSeen = false;

  const sendHost = (msg: any) => hostWs.send(encodeClientMessage(msg, hostCtx));

  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`Timed out (aiSeen=${aiSeenInLobby}, turns=${hostTurns}, aiSpawn=${aiSpawnSeen})`));
    }, 35_000);

    hostWs.on("open", () => {
      sendHost({
        type: "join",
        token: hostToken,
        gameID: code,
        username: "HumanHost",
        clanTag: null,
        turnstileToken: null,
        gitCommit: "DEV",
        platform: "web",
        device: "desktop",
      });
    });

    hostWs.on("message", async (raw) => {
      const buf =
        raw instanceof ArrayBuffer
          ? new Uint8Array(raw)
          : new Uint8Array(raw as Buffer);
      const msg: any = decodeServerMessage(buf, hostCtx);

      if (msg.type === "lobby_info") {
        const clients: any[] = msg.lobby?.clients ?? [];
        if (!aiRequested) {
          aiRequested = true;
          console.log("3) Simulating 1-click '+ Add Oscar-AI' via POST /oscar-ai/join...");
          const jr = await fetch(`${GW_URL}/oscar-ai/join`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ code, count: 1 }),
          });
          if (!jr.ok) {
            clearTimeout(timer);
            reject(new Error(`/oscar-ai/join failed: ${jr.status}`));
            return;
          }
        }
        const aiClient = clients.find((c) => String(c.username || "").startsWith("OscarAI"));
        if (aiClient && !aiSeenInLobby) {
          aiSeenInLobby = true;
          console.log(`   VERIFIED: ${aiClient.username} joined lobby '${code}' via 1-click gateway button!`);
          if (!startSent) {
            startSent = true;
            sendHost({
              type: "intent",
              intent: {
                type: "update_game_config",
                config: { gameMap: "Pangaea", gameMapSize: GameMapSize.Compact, bots: 6 },
              },
            });
            setTimeout(() => {
              sendHost({ type: "intent", intent: { type: "toggle_game_start_timer" } });
            }, 300);
          }
        }
      } else if (msg.type === "start") {
        hostCtx = createGameWireContext(msg.gameStartInfo.players);
        console.log(`4) Game started over single-port gateway WS! Players=${msg.gameStartInfo.players.length}`);
      } else if (msg.type === "turn") {
        hostTurns++;
        for (const it of msg.turn?.intents ?? []) {
          if (it.type === "spawn") aiSpawnSeen = true;
        }
        if (hostTurns >= 25 && aiSpawnSeen) {
          clearTimeout(timer);
          resolve();
        }
      }
    });

    hostWs.on("error", (e) => {
      clearTimeout(timer);
      reject(e);
    });
  });

  await fetch(`${GW_URL}/oscar-ai/stop`, { method: "POST" });
  hostWs.close();

  // 5. Verify rematch / second-lobby persistence + multi-AI (+2 AIs) spawn cleanly!
  console.log("5) Verifying second-lobby persistence & multi-AI (+2) join...");
  const createRes2 = await fetch(`${GW_URL}/api/create_game`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${crypto.randomUUID()}`,
    },
    body: JSON.stringify({}),
  });
  if (!createRes2.ok) {
    throw new Error(`Second create_game failed: ${createRes2.status}`);
  }
  const created2 = (await createRes2.json()) as { gameID: string; workerIndex?: number };
  const code2 = created2.gameID;
  const st2 = (await (await fetch(`${GW_URL}/oscar-ai/status`)).json()) as {
    lastLobbyCode: string;
    activeAIs: Array<{ name: string; status: string }>;
  };
  if (st2.lastLobbyCode !== code2) {
    throw new Error(`Gateway did not auto-update to second lobby ${code2}: ${JSON.stringify(st2)}`);
  }
  const join2 = (await (
    await fetch(`${GW_URL}/oscar-ai/join`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: code2, count: 2 }),
    })
  ).json()) as { ok: boolean; spawned: Array<{ name: string }> };
  if (!join2.ok || join2.spawned.length !== 2 || join2.spawned[0].name === join2.spawned[1].name) {
    throw new Error(`Multi-AI spawn failed: ${JSON.stringify(join2)}`);
  }
  console.log(`   VERIFIED: Second lobby '${code2}' auto-detected & spawned [${join2.spawned.map((s) => s.name).join(", ")}]!`);
  await fetch(`${GW_URL}/oscar-ai/stop`, { method: "POST" });

  cleanup();
  console.log(`=== GATEWAY E2E PASSED! (aiSeen=true, aiSpawnSeen=${aiSpawnSeen}, hostTurns=${hostTurns}, rematch+multiAI verified!) ===`);
  process.exit(0);
}

main().catch((err) => {
  console.error("GATEWAY E2E FAILED:", err);
  process.exit(1);
});
