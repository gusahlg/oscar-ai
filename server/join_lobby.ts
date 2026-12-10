/**
 * Real Private-Lobby Invite-Code AI Client for the self-hosted FrontWars/OpenFront server.
 *
 * Connects over the real binary `zbin` WebSocket protocol using ONLY an invite code (`--code`),
 * maintains canonical lockstep state via `@openfront/engine`, queries our pure-Rust AI binary
 * (`front-live-client ipc-brain` running StartLocationNet + StrategyNet + Tactical Engine),
 * and transmits real `ClientIntentMessage` frames back to the server!
 */
import { spawn, ChildProcessWithoutNullStreams } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import WebSocket from "../vendor/OpenFrontIO/node_modules/ws/index.js";
import { killProcessTree, resolveExecutablePath, rustBinaryPath } from "./platform.ts";

import { GameMapSize, PlayerType, UnitType } from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import { MapFiles } from "../vendor/OpenFrontIO/packages/engine-api/src/game/MapFiles.ts";
import { createGameRunner, GameRunner } from "../vendor/OpenFrontIO/packages/engine/src/GameRunner.ts";
import { simpleHash } from "../vendor/OpenFrontIO/packages/engine-lib/src/Util.ts";
import {
  createGameWireContext,
  decodeServerMessage,
  encodeClientMessage,
} from "../vendor/OpenFrontIO/packages/shared/src/ZbinWire.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const mapsRoot = path.join(repoRoot, "vendor/OpenFrontIO/resources/maps");

function parseArgs() {
  const args = process.argv.slice(2);
  const get = (flag: string, def: string) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : def;
  };
  return {
    code: get("--code", ""),
    name: get("--name", "FrontAI"),
    host: get("--host", "localhost"),
    numWorkers: parseInt(get("--num-workers", "2"), 10),
    basePort: parseInt(get("--base-port", "3001"), 10),
    wsUrl: get("--ws-url", ""),
    gitCommit: get("--git-commit", "DEV"),
    ruleset: get("--ruleset", "openfront"),
    startWeights: get("--start-weights", path.join(repoRoot, "weights/start_net.fwai")),
    strategyWeights: get(
      "--strategy-weights",
      fs.existsSync(path.join(repoRoot, "weights/strategy_net_openfront.fwai"))
        ? path.join(repoRoot, "weights/strategy_net_openfront.fwai")
        : path.join(repoRoot, "weights/strategy_net.fwai"),
    ),
    rustBin: resolveExecutablePath(get("--rust-bin", rustBinaryPath(repoRoot, "front-live-client"))),
    decisionTicks: parseInt(get("--decision-ticks", "6"), 10),
    maxTicks: parseInt(get("--max-ticks", "0"), 10),
  };
}

function findMapDir(gameMapName: string): string {
  // Scan resources/maps/*/manifest.json to match either manifest.id or manifest.name or folder name
  const lower = gameMapName.toLowerCase().replace(/[^a-z0-9]/g, "");
  const direct = path.join(mapsRoot, lower);
  if (fs.existsSync(path.join(direct, "manifest.json"))) {
    return direct;
  }
  for (const entry of fs.readdirSync(mapsRoot)) {
    const dir = path.join(mapsRoot, entry);
    const mfPath = path.join(dir, "manifest.json");
    if (!fs.existsSync(mfPath)) continue;
    const mf = JSON.parse(fs.readFileSync(mfPath, "utf-8"));
    if (mf.id === gameMapName || mf.name === gameMapName || entry === lower) {
      return dir;
    }
  }
  throw new Error(`Could not locate map directory for '${gameMapName}' in ${mapsRoot}`);
}

function loadMapFiles(gameMapName: string, mapSize: GameMapSize): { mapDir: string; variant: string; files: MapFiles } {
  const mapDir = findMapDir(gameMapName);
  const manifest = JSON.parse(fs.readFileSync(path.join(mapDir, "manifest.json"), "utf-8"));
  const readOpt = (fname: string) => {
    const p = path.join(mapDir, fname);
    return fs.existsSync(p) ? new Uint8Array(fs.readFileSync(p)) : undefined;
  };
  const variant = mapSize === GameMapSize.Compact ? "map4x" : "map";
  const files: MapFiles = {
    map: gameMapName as any,
    mapSize,
    manifest,
    mapBin: readOpt("map.bin"),
    map4xBin: readOpt("map4x.bin"),
    map16xBin: readOpt("map16x.bin"),
  };
  return { mapDir, variant, files };
}

class RustBrainClient {
  private proc: ChildProcessWithoutNullStreams;
  private rl: readline.Interface;
  private pending: Array<{ resolve: (line: string) => void; reject: (err: Error) => void }> = [];
  private closed = false;

  constructor(rustBin: string, startWeights: string, strategyWeights: string, ruleset: string) {
    const resolvedBin = resolveExecutablePath(rustBin);
    const cmdArgs = ["ipc-brain", "--ruleset", ruleset];
    if (fs.existsSync(startWeights)) {
      cmdArgs.push("--start-weights", startWeights);
    }
    if (fs.existsSync(strategyWeights)) {
      cmdArgs.push("--strategy-weights", strategyWeights);
    }
    this.proc = spawn(resolvedBin, cmdArgs, {
      stdio: ["pipe", "pipe", "inherit"],
      windowsHide: true,
    });
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => {
      const waiter = this.pending.shift();
      if (waiter) waiter.resolve(line);
    });
    const failPending = (err: Error) => {
      while (this.pending.length > 0) {
        const waiter = this.pending.shift();
        waiter?.reject(err);
      }
    };
    this.proc.on("error", (err) => {
      failPending(new Error(`Failed to launch Rust brain '${resolvedBin}': ${err.message}`));
    });
    this.proc.on("exit", (code, signal) => {
      if (!this.closed) {
        failPending(new Error(`Rust brain exited unexpectedly (code=${code ?? "null"}, signal=${signal ?? "null"})`));
      }
    });
  }

  async send(msg: unknown): Promise<any> {
    return new Promise((resolve, reject) => {
      this.pending.push({
        resolve: (line) => {
          try {
            resolve(JSON.parse(line));
          } catch (err) {
            reject(err);
          }
        },
        reject,
      });
      this.proc.stdin.write(JSON.stringify(msg) + "\n");
    });
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    this.rl.close();
    killProcessTree(this.proc);
  }
}

function encodeOwnerRLE(game: any): number[] {
  const map = game.map();
  const w = map.width();
  const h = map.height();
  const total = w * h;
  const out: number[] = [];
  let curOwner = map.ownerID(0);
  let run = 1;
  for (let t = 1; t < total; t++) {
    const ow = map.ownerID(t);
    if (ow === curOwner) {
      run++;
    } else {
      out.push(curOwner, run);
      curOwner = ow;
      run = 1;
    }
  }
  out.push(curOwner, run);
  return out;
}

function mapWireIntentToOpenFront(wi: any, game: any, myPlayer: any): any | null {
  switch (wi.type) {
    case "spawn":
      return { type: "spawn", tile: wi.tile };
    case "attack":
      return {
        type: "attack",
        targetID: wi.target_id ?? null,
        troops: Math.max(1, Math.floor(wi.troops)),
      };
    case "boat":
      return {
        type: "boat",
        dst: wi.dst,
        troops: Math.max(1, Math.floor(wi.troops)),
      };
    case "build_unit":
      return {
        type: "build_unit",
        unit: wi.unit as UnitType,
        tile: wi.tile,
      };
    case "upgrade_structure":
      return {
        type: "upgrade_structure",
        unit: wi.unit as UnitType,
        unitId: wi.unit_id,
      };
    case "cancel_attack": {
      if (!myPlayer) return null;
      const atk = myPlayer
        .outgoingAttacks()
        .find((a: any) => a.target()?.isPlayer() && a.target().id() === wi.target_id);
      if (!atk) return null;
      return { type: "cancel_attack", attackID: atk.id() };
    }
    case "allianceRequest": {
      if (myPlayer && game) {
        const target = game.allPlayers().find((p: any) => p.id() === wi.recipient);
        if (!target || !target.isAlive() || myPlayer.isFriendly?.(target)) return null;
        const hasIncoming = myPlayer
          .incomingAllianceRequests?.()
          ?.some((r: any) => r.requestor().id() === wi.recipient);
        if (!hasIncoming && typeof myPlayer.canSendAllianceRequest === "function" && !myPlayer.canSendAllianceRequest(target)) {
          return null;
        }
      }
      return { type: "allianceRequest", recipient: wi.recipient };
    }
    case "breakAlliance":
      return { type: "breakAlliance", recipient: wi.recipient };
    default:
      return null;
  }
}

async function main() {
  const opts = parseArgs();
  if (!opts.code) {
    console.error("Usage: npx tsx server/join_lobby.ts --code <INVITE_CODE> [--name FrontAI]");
    process.exit(1);
  }

  const workerIdx = Math.abs(simpleHash(opts.code)) % opts.numWorkers;
  const wsUrl = opts.wsUrl || `ws://${opts.host}:${opts.basePort + workerIdx}/`;
  const token = crypto.randomUUID();

  console.log(`[FrontAI] Connecting to private lobby '${opts.code}' at ${wsUrl} as '${opts.name}'...`);
  const brain = new RustBrainClient(opts.rustBin, opts.startWeights, opts.strategyWeights, opts.ruleset);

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
  let spawnIntentsSent = 0;
  let pingTimer: NodeJS.Timeout | null = null;
  let processingChain = Promise.resolve();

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

  async function queryBrainAndAct(tick: number) {
    if (!runner || !myClientID) return;
    const game: any = runner.game;
    const me = game.playerByClientID(myClientID);
    if (me) myPlayerID = me.id();
    const myIdStr = myPlayerID ?? myClientID;

    const inSpawn = game.inSpawnPhase();
    const spawnTurns = game.config().numSpawnPhaseTurns();

    // Throttle calls: every 15 ticks in spawn phase (after tick 1), every `decisionTicks` in live play
    if (inSpawn) {
      if (spawnIntentsSent > 0 && tick % 25 !== 0) return;
    } else {
      if (tick % opts.decisionTicks !== 0) return;
      if (!me || !me.isAlive()) return;
    }

    const allPlayers = game.allPlayers().map((p: any) => ({
      id: p.id(),
      small_id: p.smallID(),
      name: p.name(),
      player_type:
        p.type() === PlayerType.Bot
          ? "BOT"
          : p.type() === PlayerType.Nation
            ? "NATION"
            : "HUMAN",
      alive: p.isAlive(),
      has_spawned: p.hasSpawned(),
      spawn_tile: p.spawnTile?.() ?? null,
      troops: Number(p.troops()),
      gold: Number(p.gold()),
      is_traitor: p.isTraitor(),
    }));

    const structures: any[] = [];
    const nukes: any[] = [];
    const attacks: any[] = [];
    const alliances: Array<[string, string]> = [];
    const seenAlliances = new Set<string>();

    for (const p of game.players()) {
      for (const u of p.units()) {
        const ut = u.type();
        if (
          ut === UnitType.City ||
          ut === UnitType.Port ||
          ut === UnitType.Factory ||
          ut === UnitType.DefensePost ||
          ut === UnitType.MissileSilo ||
          ut === UnitType.SAMLauncher
        ) {
          structures.push({
            id: u.id(),
            owner_small_id: p.smallID(),
            unit_type: ut,
            tile: u.tile(),
            level: u.level(),
            under_construction: u.isUnderConstruction(),
            in_cooldown: u.isInCooldown?.() ?? false,
          });
        } else if (
          ut === UnitType.AtomBomb ||
          ut === UnitType.HydrogenBomb ||
          ut === UnitType.MIRV ||
          ut === UnitType.MIRVWarhead
        ) {
          if (u.isActive?.() !== false) {
            nukes.push({
              owner_small_id: p.smallID(),
              unit_type: ut,
              dst_tile: u.tileTarget?.() ?? u.tile(),
              current_tile: u.tile(),
            });
          }
        }
      }
      for (const a of p.outgoingAttacks()) {
        if (!a.isActive()) continue;
        const tgt = a.target();
        attacks.push({
          attacker_small_id: p.smallID(),
          target_small_id: tgt?.isPlayer() ? tgt.smallID() : 0,
          troops: Number(a.troops()),
          retreating: a.retreating(),
        });
      }
      for (const al of p.alliances()) {
        const other = al.other(p);
        const key = [p.id(), other.id()].sort().join(":");
        if (!seenAlliances.has(key)) {
          seenAlliances.add(key);
          alliances.push([p.id(), other.id()]);
        }
      }
    }

    const incomingRequests = me
      ? me.incomingAllianceRequests().map((r: any) => r.requestor().id())
      : [];

    const stateMsg = {
      type: "state",
      tick,
      in_spawn_phase: inSpawn,
      spawn_phase_ticks: spawnTurns,
      my_id: myIdStr,
      owner_rle: encodeOwnerRLE(game),
      players: allPlayers,
      structures,
      attacks,
      alliances,
      incoming_requests: incomingRequests,
      mirvs_launched: game.mirvsLaunched?.() ?? 0,
      nukes,
    };

    const resp = await brain.send(stateMsg);
    if (!resp || !Array.isArray(resp.intents)) return;

    for (const wi of resp.intents) {
      const ofIntent = mapWireIntentToOpenFront(wi, game, me);
      if (!ofIntent) continue;
      sendClientMsg({ type: "intent", intent: ofIntent });
      intentsSentCount++;
      if (ofIntent.type === "spawn") {
        spawnIntentsSent++;
        console.log(`[FrontAI] Sent SPAWN intent at tile=${ofIntent.tile} (tick=${tick})`);
      } else if (intentsSentCount <= 12 || intentsSentCount % 15 === 0) {
        console.log(`[FrontAI] Sent intent #${intentsSentCount} (tick=${tick}): ${JSON.stringify(ofIntent)}`);
      }
    }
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

            const { mapDir, variant, files } = loadMapFiles(
              gsi.config.gameMap,
              gsi.config.gameMapSize ?? GameMapSize.Normal,
            );
            runner = await createGameRunner(gsi, myClientID ?? undefined, files, (gu: any) => {
              if ("errMsg" in gu) {
                console.error("[FrontAI] Engine error:", gu.errMsg);
              }
            });

            await brain.send({
              type: "init",
              map_dir: mapDir,
              variant,
              win_threshold_tenths: winTenths,
              my_id: myClientID ?? "",
            });
            started = true;

            for (const t of msg.turns ?? []) {
              runner.addTurn(t);
              runner.executeNextTick();
            }
            await queryBrainAndAct(runner.game.ticks());
            break;
          }
          case "turn": {
            if (!started || !runner) break;
            runner.addTurn(msg.turn);
            runner.executeNextTick();
            const tick = runner.game.ticks();
            await queryBrainAndAct(tick);

            if (tick % 100 === 0 && myClientID) {
              const me: any = runner.game.playerByClientID(myClientID);
              if (me) {
                const landPct = (me.numTilesOwned() / Math.max(1, runner.game.numLandTiles())) * 100;
                console.log(
                  `[FrontAI] tick=${tick} alive=${me.isAlive()} tiles=${me.numTilesOwned()} (${landPct.toFixed(2)}%) ` +
                    `troops=${Math.floor(Number(me.troops()))} gold=${Number(me.gold())} intents=${intentsSentCount}`,
                );
              }
            }
            if (runner.game.getWinner?.() !== null && runner.game.getWinner?.() !== undefined) {
              console.log(`[FrontAI] GAME_OVER at tick=${tick}; exiting cleanly.`);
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
    console.log(
      `[FrontAI] Disconnected (code=${code}, reason=${reason.toString()}). Total intents sent: ${intentsSentCount}`,
    );
    brain.close();
    process.exit(0);
  });

  ws.on("error", (err) => {
    console.error("[FrontAI] WebSocket error:", err);
    if (pingTimer) clearInterval(pingTimer);
    brain.close();
    process.exit(1);
  });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
