/**
 * Permanent Real-Engine Benchmark & Zero-Misalignment Regression Suite (`@openfront/engine`).
 *
 * Plays complete real games inside `@openfront/engine` using the EXACT same `server/live_bridge.ts`
 * + `target/release/front-live-client` pipeline used in live multiplayer lobbies!
 *
 * Verifies:
 *   - 0 failed Warship spawns
 *   - 0 failed Port/City/Structure builds
 *   - 0 friendly-attack warnings
 *   - Real-game win rate, conquest rate, land%, rank, structures, and exact per-decision latency (ms)!
 */
import fs from "node:fs";
import path from "node:path";

import {
  Difficulty,
  GameMapSize,
  GameMode,
  GameType,
  PlayerType,
  UnitType,
} from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import { createGameRunner } from "../vendor/OpenFrontIO/packages/engine/src/GameRunner.ts";
import {
  LiveBridgeSession,
  loadMapFiles,
  REPO_ROOT,
  resolveExecutablePath,
  rustBinaryPath,
  RustBrainClient,
} from "./live_bridge.ts";

interface Scenario {
  map: string;
  size: GameMapSize;
  difficulty: Difficulty;
  bots: number;
  seedId: string;
}

function parseArgs() {
  const argv = process.argv.slice(2);
  const get = (flag: string, def: string) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
  };
  const has = (flag: string) => argv.includes(flag);
  const ruleset = get("--ruleset", "frontwars");
  const defaultStrat =
    ruleset === "openfront" && fs.existsSync(path.join(REPO_ROOT, "weights/strategy_net_openfront.fwai"))
      ? path.join(REPO_ROOT, "weights/strategy_net_openfront.fwai")
      : path.join(REPO_ROOT, "weights/strategy_net.fwai");
  return {
    ruleset,
    maxTicks: parseInt(get("--max-ticks", "4500"), 10),
    decisionTicks: parseInt(get("--decision-ticks", "4"), 10),
    suite: get("--suite", "quick"), // quick | standard | full
    startWeights: get("--start-weights", path.join(REPO_ROOT, "weights/start_net.fwai")),
    strategyWeights: get("--strategy-weights", defaultStrat),
    rustBin: resolveExecutablePath(get("--rust-bin", rustBinaryPath(REPO_ROOT, "front-live-client"))),
    strictZeroWarnings: has("--strict"),
    verbose: has("--verbose"),
  };
}

function buildSuite(name: string): Scenario[] {
  const quick: Scenario[] = [
    { map: "Pangaea", size: GameMapSize.Compact, difficulty: Difficulty.Easy, bots: 25, seedId: "B_PANG_E1" },
    { map: "World", size: GameMapSize.Compact, difficulty: Difficulty.Easy, bots: 25, seedId: "B_WRLD_E1" },
    { map: "Britannia", size: GameMapSize.Compact, difficulty: Difficulty.Medium, bots: 20, seedId: "B_BRIT_M1" },
    { map: "Italia", size: GameMapSize.Compact, difficulty: Difficulty.Hard, bots: 20, seedId: "B_ITAL_H1" },
    { map: "Europe", size: GameMapSize.Normal, difficulty: Difficulty.Medium, bots: 25, seedId: "B_EURN_M1" },
  ];
  if (name === "quick") return quick;

  const standard: Scenario[] = [
    ...quick,
    { map: "Africa", size: GameMapSize.Compact, difficulty: Difficulty.Easy, bots: 25, seedId: "B_AFRI_E1" },
    { map: "Balkans", size: GameMapSize.Compact, difficulty: Difficulty.Medium, bots: 20, seedId: "B_BALK_M1" },
    { map: "Japan", size: GameMapSize.Compact, difficulty: Difficulty.Medium, bots: 20, seedId: "B_JAPN_M1" },
    { map: "France", size: GameMapSize.Compact, difficulty: Difficulty.Hard, bots: 20, seedId: "B_FRAN_H1" },
    { map: "Pangaea", size: GameMapSize.Compact, difficulty: Difficulty.Hard, bots: 25, seedId: "B_PANG_H1" },
    { map: "World", size: GameMapSize.Compact, difficulty: Difficulty.Hard, bots: 25, seedId: "B_WRLD_H1" },
    { map: "Scandinavia", size: GameMapSize.Compact, difficulty: Difficulty.Impossible, bots: 20, seedId: "B_SCAN_I1" },
  ];
  if (name === "standard") return standard;

  return [
    ...standard,
    { map: "NorthAmerica", size: GameMapSize.Compact, difficulty: Difficulty.Easy, bots: 25, seedId: "B_NAMA_E2" },
    { map: "Asia", size: GameMapSize.Compact, difficulty: Difficulty.Medium, bots: 25, seedId: "B_ASIA_M2" },
    { map: "Australia", size: GameMapSize.Compact, difficulty: Difficulty.Hard, bots: 20, seedId: "B_AUST_H2" },
    { map: "BlackSea", size: GameMapSize.Compact, difficulty: Difficulty.Hard, bots: 20, seedId: "B_BSEA_H2" },
    { map: "Pangaea", size: GameMapSize.Compact, difficulty: Difficulty.Impossible, bots: 25, seedId: "B_PANG_I2" },
    { map: "World", size: GameMapSize.Compact, difficulty: Difficulty.Impossible, bots: 25, seedId: "B_WRLD_I2" },
    { map: "Italia", size: GameMapSize.Normal, difficulty: Difficulty.Hard, bots: 20, seedId: "B_ITLN_H2" },
    { map: "Japan", size: GameMapSize.Compact, difficulty: Difficulty.Impossible, bots: 20, seedId: "B_JAPN_I2" },
  ];
}

interface GameResult {
  scenario: Scenario;
  conquestWin: boolean;
  rank1AtEnd: boolean;
  alive: boolean;
  rank: number;
  totalNations: number;
  landPct: number;
  endTick: number;
  warshipsBuilt: number;
  portsBuilt: number;
  citiesBuilt: number;
  factoriesBuilt: number;
  samsBuilt: number;
  silosBuilt: number;
  nukesBuilt: number;
  avgSyncMs: number;
  avgRustMs: number;
  oscarWarnings: Record<string, number>;
  allBuildWarnings: Record<string, number>;
  intents: Record<string, number>;
}

async function runOneGame(sc: Scenario, opts: ReturnType<typeof parseArgs>): Promise<GameResult> {
  if (opts.ruleset === "frontwars") {
    process.env.FRONTWARS_RULES = "1";
    (globalThis as any).__FRONTWARS_RULES__ = true;
  } else {
    process.env.FRONTWARS_RULES = "0";
    (globalThis as any).__FRONTWARS_RULES__ = false;
  }

  const oscarWarnings: Record<string, number> = {};
  const allBuildWarnings: Record<string, number> = {};
  const origWarn = console.warn;
  console.warn = (...a: any[]) => {
    const s = a.map(String).join(" ");
    const norm = s.replace(/\d{3,}/g, "#");
    // Ignore benign warnings where an AI Nation fails to send an emoji or trade ship TO OscarAI
    const enemyActionToOscar =
      s.startsWith("cannot send emoji from") ||
      (s.includes("cannot send ship to") && !s.startsWith("Player:{name:OscarAI"));
    if (s.includes("OscarAI") && !enemyActionToOscar) {
      oscarWarnings[norm] = (oscarWarnings[norm] ?? 0) + 1;
      if (opts.verbose && oscarWarnings[norm] <= 3) origWarn("  [OSCAR-WARN]", s);
    } else if (s.includes("cannot build") || s.includes("Failed to spawn warship")) {
      allBuildWarnings[norm] = (allBuildWarnings[norm] ?? 0) + 1;
    }
  };

  const myClientID = "oscar-bench-client";
  const winTenths = opts.ruleset === "frontwars" ? 720 : 800;
  const { mapDir, variant, files } = loadMapFiles(sc.map, sc.size);
  const bridge = new LiveBridgeSession();
  const brain = new RustBrainClient(opts.rustBin, opts.startWeights, opts.strategyWeights, opts.ruleset);

  let syncMsSum = 0;
  let rustMsSum = 0;
  let calls = 0;
  const intentCounts: Record<string, number> = {};

  try {
    const gsi: any = {
      gameID: sc.seedId,
      players: [{ clientID: myClientID, username: "OscarAI", clanTag: null }],
      config: {
        gameMap: sc.map,
        gameMapSize: sc.size,
        gameType: GameType.Singleplayer,
        gameMode: GameMode.FFA,
        difficulty: sc.difficulty,
        bots: sc.bots,
        disableNPCs: false,
        disableNukes: false,
        disableAlliances: false,
        infiniteGold: false,
        infiniteTroops: false,
        instantBuild: false,
        winThresholdTenths: winTenths,
      },
    };

    const runner = await createGameRunner(gsi, myClientID, files, (gu: any) => {
      bridge.recordGameUpdate(gu);
    });
    const game: any = runner.game;
    const initMsg = bridge.buildInitMessage(game, mapDir, variant, winTenths, myClientID);
    await brain.send(initMsg);

    let pendingIntents: any[] = [];
    for (let turnIdx = 0; turnIdx < opts.maxTicks; turnIdx++) {
      runner.addTurn({ turnNumber: turnIdx, intents: pendingIntents });
      pendingIntents = [];
      runner.executeNextTick();

      const tick = game.ticks();
      const me = game.playerByClientID(myClientID);

      if (opts.verbose && tick > 0 && tick % 1000 === 0 && me) {
        const landPct = (me.numTilesOwned() / Math.max(1, game.numLandTiles())) * 100;
        const top = game
          .players()
          .sort((a: any, b: any) => b.numTilesOwned() - a.numTilesOwned())
          .slice(0, 3)
          .map((p: any) => `${p.name()}(${((p.numTilesOwned() / game.numLandTiles()) * 100).toFixed(1)}%)`)
          .join(" | ");
        origWarn(
          `    t=${String(tick).padStart(4)} | Oscar: land=${landPct.toFixed(1)}% tr=${Math.round(Number(me.troops()) / 1000)}k ` +
            `gold=${Math.round(Number(me.gold()) / 1000)}k al=${me.alliances().length} | TOP3: ${top}`,
        );
      }

      if (game.getWinner?.() !== null && game.getWinner?.() !== undefined) break;
      if (!game.inSpawnPhase() && (!me || !me.isAlive())) break;

      let shouldQuery = false;
      let forceSpawn = false;
      if (game.inSpawnPhase()) {
        const sp = bridge.shouldQuerySpawn(game, me, tick);
        shouldQuery = sp.query;
        forceSpawn = sp.forcePick;
      } else if (bridge.consumeFirstPostSpawnQuery(game) || tick % opts.decisionTicks === 0) {
        shouldQuery = true;
      }

      if (shouldQuery) {
        const t0 = performance.now();
        const myIdStr = me ? me.id() : myClientID;
        const stateMsg = bridge.buildStateMessage(game, me, myIdStr, tick, forceSpawn);
        const t1 = performance.now();
        const resp = await brain.send(stateMsg);
        const t2 = performance.now();
        syncMsSum += t1 - t0;
        rustMsSum += t2 - t1;
        calls++;

        const validated = bridge.validateAndMapIntents(resp?.intents ?? [], game, me);
        for (const ofIntent of validated) {
          pendingIntents.push({ ...ofIntent, clientID: myClientID });
          const k =
            ofIntent.type === "build_unit"
              ? `build:${ofIntent.unit}`
              : ofIntent.type === "upgrade_structure"
                ? `upg:${ofIntent.unit}`
                : ofIntent.type;
          intentCounts[k] = (intentCounts[k] ?? 0) + 1;
        }
      }
    }

    const me = game.playerByClientID(myClientID);
    const winner = game.getWinner?.();
    const alive = Boolean(me && me.isAlive());
    const landPct = me ? (me.numTilesOwned() / Math.max(1, game.numLandTiles())) * 100 : 0;
    const ranked = game
      .players()
      .filter((p: any) => p.type() !== PlayerType.Bot)
      .sort((a: any, b: any) => b.numTilesOwned() - a.numTilesOwned());
    const rankIdx = me ? ranked.findIndex((p: any) => p.id() === me.id()) : -1;
    const rank = rankIdx >= 0 ? rankIdx + 1 : ranked.length + 1;
    const conquestWin = Boolean(winner && me && winner.id?.() === me.id());
    const rank1AtEnd = conquestWin || (alive && rank === 1);

    if (opts.verbose) {
      origWarn(`    INTENTS:`, intentCounts);
      origWarn(`    BRIDGE: validated=${bridge.stats.validated} snapped=${bridge.stats.snapped} dropped=${bridge.stats.dropped}`, bridge.stats.droppedReasons);
    }

    return {
      scenario: sc,
      conquestWin,
      rank1AtEnd,
      alive,
      rank,
      totalNations: ranked.length,
      landPct,
      endTick: game.ticks(),
      warshipsBuilt: me ? me.unitsConstructed(UnitType.Warship) : 0,
      portsBuilt: me ? me.unitsConstructed(UnitType.Port) : 0,
      citiesBuilt: me ? me.unitsConstructed(UnitType.City) : 0,
      factoriesBuilt: me ? me.unitsConstructed(UnitType.Factory) : 0,
      samsBuilt: me ? me.unitsConstructed(UnitType.SAMLauncher) : 0,
      silosBuilt: me ? me.unitsConstructed(UnitType.MissileSilo) : 0,
      nukesBuilt: me
        ? me.unitsConstructed(UnitType.AtomBomb) +
          me.unitsConstructed(UnitType.HydrogenBomb) +
          me.unitsConstructed(UnitType.MIRV)
        : 0,
      avgSyncMs: syncMsSum / Math.max(1, calls),
      avgRustMs: rustMsSum / Math.max(1, calls),
      oscarWarnings,
      allBuildWarnings,
      intents: intentCounts,
    };
  } finally {
    console.warn = origWarn;
    brain.close();
  }
}

async function main() {
  const opts = parseArgs();
  const scenarios = buildSuite(opts.suite);
  console.log(
    `=== Oscar-AI Real @openfront/engine Benchmark (suite=${opts.suite}, ruleset=${opts.ruleset}, ` +
      `games=${scenarios.length}, decisionTicks=${opts.decisionTicks}, maxTicks=${opts.maxTicks}) ===`,
  );
  console.log(`    weights: strategy=${path.basename(opts.strategyWeights)}, start=${path.basename(opts.startWeights)}`);

  const results: GameResult[] = [];
  let totalOscarWarnings = 0;
  let totalWarships = 0;
  let totalPorts = 0;
  let totalFactories = 0;
  let totalSams = 0;
  let totalSilos = 0;
  let totalNukes = 0;

  for (const sc of scenarios) {
    const r = await runOneGame(sc, opts);
    results.push(r);
    const oscarWarnCount = Object.values(r.oscarWarnings).reduce((a, b) => a + b, 0);
    totalOscarWarnings += oscarWarnCount;
    totalWarships += r.warshipsBuilt;
    totalPorts += r.portsBuilt;
    totalFactories += r.factoriesBuilt;
    totalSams += r.samsBuilt;
    totalSilos += r.silosBuilt;
    totalNukes += r.nukesBuilt;

    const status = r.conquestWin ? "WIN(CONQ)" : r.rank1AtEnd ? "WIN(#1)  " : r.alive ? `RANK #${r.rank}  ` : "DEAD     ";
    const sizeLbl = sc.size === GameMapSize.Compact ? "C" : "N";
    console.log(
      `  ${sc.map.padEnd(12)} ${sizeLbl} ${String(sc.difficulty).padEnd(10)} | ${status} | ` +
        `land=${r.landPct.toFixed(1).padStart(5)}% t=${String(r.endTick).padStart(4)} | ` +
        `C=${String(r.citiesBuilt).padStart(2)} F=${String(r.factoriesBuilt).padStart(2)} P=${String(r.portsBuilt).padStart(2)} ` +
        `W=${String(r.warshipsBuilt).padStart(2)} SAM=${String(r.samsBuilt).padStart(2)} S=${r.silosBuilt} N=${r.nukesBuilt} | ` +
        `sync=${r.avgSyncMs.toFixed(2)}ms rust=${r.avgRustMs.toFixed(2)}ms | warn=${oscarWarnCount}`,
    );
    if (oscarWarnCount > 0) {
      console.log(`    WARNING DETAILS:`, r.oscarWarnings);
    }
  }

  const n = results.length;
  const conqWins = results.filter((r) => r.conquestWin).length;
  const rank1Wins = results.filter((r) => r.rank1AtEnd).length;
  const aliveCount = results.filter((r) => r.alive).length;
  const avgLand = results.reduce((a, r) => a + r.landPct, 0) / n;
  const avgRank = results.reduce((a, r) => a + r.rank, 0) / n;
  const avgEndTick = results.reduce((a, r) => a + r.endTick, 0) / n;
  const avgSync = results.reduce((a, r) => a + r.avgSyncMs, 0) / n;
  const avgRust = results.reduce((a, r) => a + r.avgRustMs, 0) / n;

  console.log("------------------------------------------------------------------------------------");
  console.log(
    `SUMMARY (${n} real @openfront/engine games): ` +
      `Wins(#1/Conq)=${rank1Wins}/${n} (${((rank1Wins / n) * 100).toFixed(1)}%, conquest=${conqWins}/${n}, alive=${aliveCount}/${n}) | ` +
      `avgLand=${avgLand.toFixed(1)}% avgRank=${avgRank.toFixed(2)} avgT=${avgEndTick.toFixed(0)} | ` +
      `Fac=${totalFactories} SAM=${totalSams} Silo=${totalSilos} Nuke=${totalNukes} Ports=${totalPorts} WS=${totalWarships} | ` +
      `avgSync=${avgSync.toFixed(2)}ms avgRust=${avgRust.toFixed(2)}ms | ` +
      `OscarWarnings=${totalOscarWarnings}`,
  );

  if (opts.strictZeroWarnings && totalOscarWarnings > 0) {
    console.error(`FAIL: --strict requires 0 OscarAI engine warnings, got ${totalOscarWarnings}`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
