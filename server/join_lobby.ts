/**
 * Real Private-Lobby Invite-Code AI Client for the self-hosted FrontWars/OpenFront server.
 *
 * Connects over the real binary `zbin` WebSocket protocol using ONLY an invite code (`--code`),
 * maintains canonical lockstep state via `@openfront/engine`, runs non-blocking incremental IPC
 * to our pure-Rust AI binary (`front-live-client ipc-brain`), and authoritatively validates
 * every intent against `@openfront/engine` before transmitting!
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import WebSocket from "../vendor/OpenFrontIO/node_modules/ws/index.js";

import { GameMapSize } from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import { createGameRunner, GameRunner } from "../vendor/OpenFrontIO/packages/engine/src/GameRunner.ts";
import { simpleHash } from "../vendor/OpenFrontIO/packages/engine-lib/src/Util.ts";
import {
  createGameWireContext,
  decodeServerMessage,
  encodeClientMessage,
} from "../vendor/OpenFrontIO/packages/shared/src/ZbinWire.ts";
import {
  LiveBridgeSession,
  loadMapFiles,
  REPO_ROOT,
  resolveExecutablePath,
  rustBinaryPath,
  RustBrainClient,
} from "./live_bridge.ts";

function parseArgs() {
  const args = process.argv.slice(2);
  const get = (flag: string, def: string) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : def;
  };
  const ruleset = get("--ruleset", "frontwars");
  const defaultStrat =
    ruleset === "openfront" && fs.existsSync(path.join(REPO_ROOT, "weights/strategy_net_openfront.fwai"))
      ? path.join(REPO_ROOT, "weights/strategy_net_openfront.fwai")
      : path.join(REPO_ROOT, "weights/strategy_net.fwai");
  return {
    code: get("--code", ""),
    name: get("--name", "OscarAI"),
    host: get("--host", "localhost"),
    numWorkers: parseInt(get("--num-workers", "2"), 10),
    basePort: parseInt(get("--base-port", "3001"), 10),
    wsUrl: get("--ws-url", ""),
    gitCommit: get("--git-commit", "DEV"),
    ruleset,
    startWeights: get("--start-weights", path.join(REPO_ROOT, "weights/start_net.fwai")),
    strategyWeights: get("--strategy-weights", defaultStrat),
    rustBin: resolveExecutablePath(get("--rust-bin", rustBinaryPath(REPO_ROOT, "front-live-client"))),
    sshHost: get("--ssh-host", ""),
    decisionTicks: parseInt(get("--decision-ticks", "4"), 10),
    maxTicks: parseInt(get("--max-ticks", "0"), 10),
  };
}

async function main() {
  const opts = parseArgs();
  if (!opts.code) {
    console.error("Usage: npx tsx server/join_lobby.ts --code <INVITE_CODE> [--name OscarAI]");
    process.exit(1);
  }

  const workerIdx = Math.abs(simpleHash(opts.code)) % opts.numWorkers;
  const wsUrl = opts.wsUrl || `ws://${opts.host}:${opts.basePort + workerIdx}/`;
  const token = crypto.randomUUID();

  const where = opts.sshHost ? ` [brain via ssh:${opts.sshHost}]` : "";
  console.log(`[FrontAI] Connecting to private lobby '${opts.code}' at ${wsUrl} as '${opts.name}'${where}...`);
  const brain = new RustBrainClient(
    opts.rustBin,
    opts.startWeights,
    opts.strategyWeights,
    opts.ruleset,
    10000,
    opts.sshHost || undefined,
  );
  const bridge = new LiveBridgeSession();

  const cleanup = () => {
    brain.close();
  };
  process.on("exit", cleanup);
  process.on("SIGINT", () => {
    cleanup();
    process.exit(0);
  });
  process.on("SIGTERM", () => {
    cleanup();
    process.exit(0);
  });

  const ws = new WebSocket(wsUrl);
  ws.binaryType = "arraybuffer";

  let wireCtx: any = undefined;
  let myClientID: string | null = null;
  let myPlayerID: string | null = null;
  let runner: GameRunner | null = null;
  let started = false;
  let intentsSentCount = 0;
  let pingTimer: NodeJS.Timeout | null = null;
  let processingChain = Promise.resolve();

  // Non-blocking async inference control: lockstep turns NEVER stall behind Rust IPC!
  let brainInFlight = false;
  let lastDecisionTick = -100;
  let totalInferMs = 0;
  let inferCalls = 0;

  const sendClientMsg = (msg: any) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    const bytes = encodeClientMessage(msg, wireCtx);
    ws.send(bytes);
  };

  ws.on("open", () => {
    console.log(`[FrontAI] WebSocket open; sending zbin join for lobby '${opts.code}'`);
    sendClientMsg({
      type: "join",
      token,
      gameID: opts.code,
      username: opts.name,
      clanTag: null,
      turnstileToken: null,
      gitCommit: opts.gitCommit,
      platform: "web",
      device: "desktop",
    });

    pingTimer = setInterval(() => {
      sendClientMsg({ type: "ping", sentAt: Math.floor(performance.now()) });
    }, 5000);
  });

  function maybeScheduleBrainDecision(tick: number) {
    if (!runner || !myClientID || brainInFlight) return;
    const game: any = runner.game;
    const me = game.playerByClientID(myClientID);
    if (me) myPlayerID = me.id();
    const myIdStr = myPlayerID ?? myClientID;

    let forceSpawnPick = false;
    if (game.inSpawnPhase()) {
      const sp = bridge.shouldQuerySpawn(game, me, tick);
      if (!sp.query) return;
      forceSpawnPick = sp.forcePick;
    } else {
      const firstTick = bridge.consumeFirstPostSpawnQuery(game);
      if (!firstTick && tick - lastDecisionTick < opts.decisionTicks) return;
      if (!me || !me.isAlive()) return;
      lastDecisionTick = tick;
    }

    // Build incremental delta snapshot synchronously (<0.2ms!) on the lockstep thread, then infer asynchronously!
    const t0 = performance.now();
    const stateMsg = bridge.buildStateMessage(game, me, myIdStr, tick, forceSpawnPick);
    brainInFlight = true;

    brain
      .send(stateMsg)
      .then((resp) => {
        totalInferMs += performance.now() - t0;
        inferCalls++;
        if (!runner || !resp || !Array.isArray(resp.intents) || resp.intents.length === 0) return;
        const curGame: any = runner.game;
        const age = curGame.ticks() - tick;
        const isSpawnResp = resp.intents.some((it: any) => it?.type === "spawn");
        if (!isSpawnResp && age > 15) return; // Discard stale combat decision if laptop briefly paused (never drop spawn!)
        const curMe = myClientID ? curGame.playerByClientID(myClientID) : null;
        const validated = bridge.validateAndMapIntents(resp.intents, curGame, curMe);
        for (const ofIntent of validated) {
          sendClientMsg({ type: "intent", intent: ofIntent });
          intentsSentCount++;
          if (ofIntent.type === "spawn") {
            console.log(`[FrontAI] Sent SPAWN intent at tile=${ofIntent.tile} (tick=${curGame.ticks()})`);
          } else if (intentsSentCount <= 12 || intentsSentCount % 25 === 0) {
            console.log(`[FrontAI] Sent intent #${intentsSentCount} (tick=${curGame.ticks()}): ${JSON.stringify(ofIntent)}`);
          }
        }
      })
      .catch((err) => {
        if (ws.readyState === WebSocket.OPEN) {
          console.error("[FrontAI] Brain IPC error:", err instanceof Error ? err.message : err);
        }
      })
      .finally(() => {
        brainInFlight = false;
      });
  }

  ws.on("message", (raw) => {
    const buf =
      raw instanceof ArrayBuffer
        ? new Uint8Array(raw)
        : Array.isArray(raw)
          ? new Uint8Array(Buffer.concat(raw))
          : new Uint8Array(raw as Buffer);

    processingChain = processingChain
      .then(async () => {
        const msg: any = decodeServerMessage(buf, wireCtx);
        switch (msg.type) {
          case "lobby_info": {
            myClientID = msg.myClientID ?? myClientID;
            const names = (msg.lobby?.clients ?? []).map((c: any) => c.username);
            console.log(
              `[FrontAI] LOBBY_JOINED code=${opts.code} myClientID=${myClientID} players=[${names.join(", ")}]`,
            );
            break;
          }
          case "prestart": {
            console.log(`[FrontAI] PRESTART map=${msg.gameMap} size=${msg.gameMapSize}`);
            break;
          }
          case "start": {
            myClientID = msg.myClientID ?? myClientID;
            const gsi = msg.gameStartInfo;
            wireCtx = createGameWireContext(gsi.players);
            const defaultWinTenths = opts.ruleset === "frontwars" ? 720 : 800;
            const winTenths = gsi.config.winThresholdTenths ?? defaultWinTenths;
            console.log(
              `[FrontAI] GAME_START id=${gsi.gameID} map=${gsi.config.gameMap} (${gsi.config.gameMapSize}) ` +
                `win=${winTenths / 10}% players=${gsi.players.length} myClientID=${myClientID}`,
            );

            bridge.reset();
            lastDecisionTick = -100;
            const { mapDir, variant, files } = loadMapFiles(
              gsi.config.gameMap,
              gsi.config.gameMapSize ?? GameMapSize.Normal,
            );
            runner = await createGameRunner(gsi, myClientID ?? undefined, files, (gu: any) => {
              if ("errMsg" in gu) {
                console.error("[FrontAI] Engine error:", gu.errMsg);
              } else {
                bridge.recordGameUpdate(gu);
              }
            });

            const initMsg = bridge.buildInitMessage(
              runner.game,
              mapDir,
              variant,
              winTenths,
              myClientID ?? "",
            );
            await brain.send(initMsg);
            started = true;

            for (const t of msg.turns ?? []) {
              runner.addTurn(t);
              runner.executeNextTick();
            }
            maybeScheduleBrainDecision(runner.game.ticks());
            break;
          }
          case "turn": {
            if (!started || !runner) break;
            runner.addTurn(msg.turn);
            runner.executeNextTick();
            const tick = runner.game.ticks();
            maybeScheduleBrainDecision(tick);

            if (tick % 100 === 0 && myClientID) {
              const me: any = runner.game.playerByClientID(myClientID);
              if (me) {
                const landPct = (me.numTilesOwned() / Math.max(1, runner.game.numLandTiles())) * 100;
                const avgMs = inferCalls > 0 ? totalInferMs / inferCalls : 0;
                console.log(
                  `[FrontAI] tick=${tick} alive=${me.isAlive()} land=${landPct.toFixed(1)}% ` +
                    `troops=${Math.floor(Number(me.troops()))} gold=${Number(me.gold())} ` +
                    `intents=${intentsSentCount} avgMs=${avgMs.toFixed(1)}`,
                );
              }
            }
            if (runner.game.getWinner?.() !== null && runner.game.getWinner?.() !== undefined) {
              const w = runner.game.getWinner();
              console.log(`[FrontAI] GAME_OVER at tick=${tick} winner=${w?.name?.() ?? w}; exiting cleanly.`);
              ws.close();
              break;
            }
            if (opts.maxTicks > 0 && tick >= opts.maxTicks) {
              console.log(`[FrontAI] Reached maxTicks=${opts.maxTicks}; exiting cleanly.`);
              ws.close();
            }
            break;
          }
          case "error": {
            console.error(`[FrontAI] SERVER_ERROR: ${msg.error} ${msg.message ?? ""}`);
            break;
          }
          case "pong":
          case "ping":
            break;
        }
      })
      .catch((err) => {
        console.error("[FrontAI] Message handling error:", err);
      });
  });

  ws.on("close", (code, reason) => {
    if (pingTimer) clearInterval(pingTimer);
    const avgMs = inferCalls > 0 ? totalInferMs / inferCalls : 0;
    console.log(
      `[FrontAI] Disconnected (code=${code}, reason=${reason.toString()}). ` +
        `Intents=${intentsSentCount} snapped=${bridge.stats.snapped} dropped=${bridge.stats.dropped} avgMs=${avgMs.toFixed(2)}`,
    );
    cleanup();
    process.exit(0);
  });

  ws.on("error", (err) => {
    console.error("[FrontAI] WebSocket error:", err);
    if (pingTimer) clearInterval(pingTimer);
    cleanup();
    process.exit(1);
  });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
