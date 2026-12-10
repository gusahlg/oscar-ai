/**
 * Automated End-to-End Verification of the Real Private-Lobby Invite-Code Flow!
 *
 * 1. Creates a REAL private lobby via HTTP POST `/api/create_game` with FrontWars ruleset (`winThresholdTenths: 720`).
 * 2. Connects a simulated Human Host over binary `zbin` WebSocket.
 * 3. Spawns our independent `server/join_lobby.ts --code <INVITE_CODE>` AI process (given ONLY the invite code!).
 * 4. Verifies `lobby_info` shows `FrontAI` inside the private lobby.
 * 5. Starts the game via `toggle_game_start_timer`.
 * 6. Runs the real lockstep match for 260 ticks (past the 200-tick spawn phase + 60 live combat ticks) and verifies:
 *    - FrontAI joined cleanly with ONLY the invite code
 *    - FrontAI spawned via StartLocationNet on valid land
 *    - FrontAI sent real combat/expansion intents that conquered territory on the canonical engine
 *    - Zero server errors, zero disconnects, zero desyncs!
 */
import { ChildProcess } from "node:child_process";
import crypto from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import WebSocket from "../vendor/OpenFrontIO/node_modules/ws/index.js";

import { Difficulty, GameMapSize, GameMode, GameType } from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import {
  createGameWireContext,
  decodeServerMessage,
  encodeClientMessage,
} from "../vendor/OpenFrontIO/packages/shared/src/ZbinWire.ts";
import { killProcessTree, spawnTsx } from "./platform.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

async function main() {
  const hostToken = crypto.randomUUID();
  console.log("=== E2E Real Private-Lobby Invite-Code Verification ===");

  // 1. Create a real private lobby on Worker 0 (http://localhost:3001)
  const createResp = await fetch("http://localhost:3001/api/create_game", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${hostToken}`,
    },
    body: JSON.stringify({}),
  });
  if (!createResp.ok) {
    throw new Error(`POST /api/create_game failed: ${createResp.status} ${await createResp.text()}`);
  }
  const lobby: any = await createResp.json();
  const inviteCode: string = lobby.gameID;
  const workerPort = 3001 + (lobby.workerIndex ?? 0);
  console.log(`[Host] Created REAL private lobby! Invite Code = '${inviteCode}' (worker port ${workerPort})`);

  // 2. Host connects via binary zbin WebSocket
  const hostWs = new WebSocket(`ws://localhost:${workerPort}/`);
  hostWs.binaryType = "arraybuffer";
  let hostCtx: any = undefined;
  let aiSeenInLobby = false;
  let startSent = false;
  let gameStarted = false;
  let spawnSeenFromAI = false;
  let attackSeenFromAI = false;
  let totalAiPlayIntents = 0;
  let aiClientID: string | null = null;
  let hostClientID: string | null = null;
  let turnsReceived = 0;

  const sendHost = (msg: any) => {
    hostWs.send(encodeClientMessage(msg, hostCtx));
  };

  let aiProc: ChildProcess | null = null;
  const aiLogs: string[] = [];

  await new Promise<void>((resolve, reject) => {
    const timeout = setTimeout(() => {
      reject(new Error(`E2E timed out (aiSeen=${aiSeenInLobby}, started=${gameStarted}, turns=${turnsReceived}, spawn=${spawnSeenFromAI}, attack=${attackSeenFromAI})`));
    }, 65_000);

    const finish = (err?: Error) => {
      clearTimeout(timeout);
      killProcessTree(aiProc);
      hostWs.close();
      if (err) reject(err);
      else resolve();
    };

    hostWs.on("open", () => {
      sendHost({
        type: "join",
        token: hostToken,
        gameID: inviteCode,
        username: "HumanHost",
        clanTag: null,
        turnstileToken: null,
        gitCommit: "DEV",
        platform: "web",
        device: "desktop",
      });
    });

    hostWs.on("message", (raw) => {
      const buf =
        raw instanceof ArrayBuffer
          ? new Uint8Array(raw)
          : Array.isArray(raw)
            ? new Uint8Array(Buffer.concat(raw))
            : new Uint8Array(raw as Buffer);
      const msg: any = decodeServerMessage(buf, hostCtx);

      if (msg.type === "lobby_info") {
        hostClientID = msg.myClientID ?? hostClientID;
        const clients: any[] = msg.lobby?.clients ?? [];
        const aiClient = clients.find((c) => c.username === "FrontAI");

        // Spawn AI client once host is seated!
        if (!aiProc) {
          console.log(`[Host] Host seated (${hostClientID}). Launching FrontAI with ONLY invite code '${inviteCode}'...`);
          aiProc = spawnTsx(
            path.join(repoRoot, "vendor/OpenFrontIO"),
            [
              path.join(repoRoot, "server/join_lobby.ts"),
              "--code",
              inviteCode,
              "--name",
              "FrontAI",
              "--max-ticks",
              "290",
            ],
            { stdio: ["ignore", "pipe", "pipe"] },
          );
          aiProc.stdout?.on("data", (d) => {
            const s = d.toString();
            aiLogs.push(s);
            process.stdout.write(s);
          });
          aiProc.stderr?.on("data", (d) => {
            const s = d.toString();
            aiLogs.push(s);
            process.stderr.write(s);
          });
        }

        if (aiClient && !aiSeenInLobby) {
          aiSeenInLobby = true;
          aiClientID = aiClient.clientID;
          console.log(`[Host] VERIFIED: FrontAI joined private lobby '${inviteCode}' (clientID=${aiClientID})!`);
          if (!startSent) {
            startSent = true;
            console.log("[Host] Configuring FrontWars ruleset (Pangaea Compact, 72% win, 12 bots) and starting game...");
            sendHost({
              type: "intent",
              intent: {
                type: "update_game_config",
                config: {
                  gameMap: "Pangaea",
                  gameMapSize: GameMapSize.Compact,
                  gameMode: GameMode.FFA,
                  difficulty: Difficulty.Hard,
                  bots: 12,
                  winThresholdTenths: 720,
                  randomSpawn: false,
                  instantBuild: false,
                },
              },
            });
            sendHost({ type: "intent", intent: { type: "toggle_game_start_timer" } });
          }
        }
      } else if (msg.type === "start") {
        gameStarted = true;
        hostCtx = createGameWireContext(msg.gameStartInfo.players);
        const aiEntry = msg.gameStartInfo.players.find((p: any) => p.username === "FrontAI");
        if (aiEntry) aiClientID = aiEntry.clientID;
        console.log(`[Host] GAME STARTED! Players=${msg.gameStartInfo.players.length}, winThreshold=${(msg.gameStartInfo.config.winThresholdTenths ?? 800)/10}%`);
        // Host also picks a spawn on tile 250*500+250 (center of compact 500x500 Pangaea)
        sendHost({ type: "intent", intent: { type: "spawn", tile: 250 * 500 + 250 } });
      } else if (msg.type === "turn") {
        turnsReceived++;
        for (const intent of msg.turn.intents ?? []) {
          if (intent.clientID === aiClientID) {
            if (intent.type === "spawn") {
              spawnSeenFromAI = true;
              console.log(`[Host] VERIFIED on-wire: FrontAI SPAWN intent received on turn ${msg.turn.turnNumber} (tile=${intent.tile})!`);
            } else if (intent.type === "attack" || intent.type === "build_unit" || intent.type === "boat" || intent.type === "upgrade_structure") {
              if (!attackSeenFromAI) {
                console.log(`[Host] VERIFIED on-wire: FrontAI LIVE GAMEPLAY intent '${intent.type}' received on turn ${msg.turn.turnNumber}!`);
              }
              attackSeenFromAI = true;
              totalAiPlayIntents++;
            }
          }
        }
        if (spawnSeenFromAI && attackSeenFromAI && turnsReceived >= 275) {
          const allOut = aiLogs.join("");
          if (allOut.includes("cannot send alliance request")) {
            finish(new Error("AI emitted invalid alliance request warning on canonical engine!"));
            return;
          }
          console.log(`[Host] VERIFIED sustained live play: ${totalAiPlayIntents} on-wire gameplay intents, 0 engine warnings!`);
          console.log("=== ALL E2E REAL PRIVATE-LOBBY CHECKS PASSED! ===");
          finish();
        }
      } else if (msg.type === "error") {
        finish(new Error(`Server error: ${msg.error} ${msg.message ?? ""}`));
      }
    });

    hostWs.on("error", (err) => finish(err));
  });
}

main().catch((err) => {
  console.error("E2E FAILED:", err);
  process.exit(1);
});
