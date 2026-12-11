/**
 * Head-to-Head Multi-Model Arena inside real `@openfront/engine`!
 *
 * Pits multiple Oscar-AI architectures (`v7-Titan 81M`, `v7-Fast 15M`, `v6 2.66M`)
 * directly against EACH OTHER inside the exact same real `@openfront/engine` games
 * using `server/live_bridge.ts` + `front-live-client ipc-brain`!
 */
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

interface ContestantSpec {
  group: string;
  name: string;
  clientID: string;
  weights: string;
}

interface AggStats {
  entries: number;
  wins: number;
  conquests: number;
  alive: number;
  landSum: number;
  rankSum: number;
  fac: number;
  sam: number;
  silo: number;
  nuke: number;
  rustMsSum: number;
  calls: number;
}

function emptyAgg(): AggStats {
  return { entries: 0, wins: 0, conquests: 0, alive: 0, landSum: 0, rankSum: 0, fac: 0, sam: 0, silo: 0, nuke: 0, rustMsSum: 0, calls: 0 };
}

function parseArgs() {
  const argv = process.argv.slice(2);
  const get = (flag: string, def: string) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
  };
  return {
    v7t: get("--v7t", path.join(REPO_ROOT, "weights/strategy_net_v7t.fwai")),
    v7m: get("--v7m", path.join(REPO_ROOT, "weights/strategy_net_v7m.fwai")),
    v6: get("--v6", path.join(REPO_ROOT, "weights/strategy_net_v6.fwai")),
    startWeights: get("--start-weights", path.join(REPO_ROOT, "weights/start_net.fwai")),
    rustBin: resolveExecutablePath(get("--rust-bin", rustBinaryPath(REPO_ROOT, "front-live-client"))),
    maxTicks: parseInt(get("--max-ticks", "4500"), 10),
    decisionTicks: parseInt(get("--decision-ticks", "4"), 10),
    npcs: argv.includes("--with-npcs"),
  };
}

async function runArenaGame(
  map: string,
  seedId: string,
  specs: ContestantSpec[],
  opts: ReturnType<typeof parseArgs>,
  agg: Record<string, AggStats>,
) {
  process.env.FRONTWARS_RULES = "1";
  (globalThis as any).__FRONTWARS_RULES__ = true;

  const origWarn = console.warn;
  console.warn = () => {};

  const winTenths = 720;
  const { mapDir, variant, files } = loadMapFiles(map, GameMapSize.Compact);

  const sessions = specs.map((sp) => ({
    spec: sp,
    bridge: new LiveBridgeSession(),
    brain: new RustBrainClient(opts.rustBin, opts.startWeights, sp.weights, "frontwars"),
    rustMs: 0,
    calls: 0,
  }));

  try {
    const gsi: any = {
      gameID: seedId,
      players: specs.map((sp) => ({ clientID: sp.clientID, username: sp.name, clanTag: null })),
      config: {
        gameMap: map,
        gameMapSize: GameMapSize.Compact,
        gameType: GameType.Private,
        gameMode: GameMode.FFA,
        difficulty: Difficulty.Hard,
        bots: 10,
        disableNPCs: !opts.npcs,
        disableNukes: false,
        disableAlliances: false,
        infiniteGold: false,
        infiniteTroops: false,
        instantBuild: false,
        winThresholdTenths: winTenths,
      },
    };

    const runner = await createGameRunner(gsi, specs[0].clientID, files, (gu: any) => {
      for (const s of sessions) s.bridge.recordGameUpdate(gu);
    });
    const game: any = runner.game;

    await Promise.all(
      sessions.map((s) => s.brain.send(s.bridge.buildInitMessage(game, mapDir, variant, winTenths, s.spec.clientID))),
    );

    let pendingIntents: any[] = [];
    for (let turnIdx = 0; turnIdx < opts.maxTicks; turnIdx++) {
      runner.addTurn({ turnNumber: turnIdx, intents: pendingIntents });
      pendingIntents = [];
      runner.executeNextTick();

      const tick = game.ticks();
      if (game.getWinner?.() !== null && game.getWinner?.() !== undefined) break;

      const queries: Promise<void>[] = [];
      for (let i = 0; i < sessions.length; i++) {
        const s = sessions[i];
        const me = game.playerByClientID(s.spec.clientID);
        if (!game.inSpawnPhase() && (!me || !me.isAlive())) continue;

        let shouldQuery = false;
        let forceSpawn = false;
        if (game.inSpawnPhase()) {
          const sp = s.bridge.shouldQuerySpawn(game, me, tick);
          shouldQuery = sp.query;
          forceSpawn = sp.forcePick;
        } else if (s.bridge.consumeFirstPostSpawnQuery(game) || (tick + i) % opts.decisionTicks === 0) {
          shouldQuery = true;
        }
        if (!shouldQuery) continue;

        const myIdStr = me ? me.id() : s.spec.clientID;
        const stateMsg = s.bridge.buildStateMessage(game, me, myIdStr, tick, forceSpawn);
        const t0 = performance.now();
        queries.push(
          s.brain.send(stateMsg).then((resp) => {
            s.rustMs += performance.now() - t0;
            s.calls++;
            const validated = s.bridge.validateAndMapIntents(resp?.intents ?? [], game, me);
            for (const ofIntent of validated) {
              pendingIntents.push({ ...ofIntent, clientID: s.spec.clientID });
            }
          }),
        );
      }
      if (queries.length > 0) await Promise.all(queries);
    }

    const winner = game.getWinner?.();
    const ranked = game
      .players()
      .filter((p: any) => p.type() !== PlayerType.Bot)
      .sort((a: any, b: any) => b.numTilesOwned() - a.numTilesOwned());
    const topPlayer = ranked[0];

    let winTag = "NONE";
    for (const s of sessions) {
      const me = game.playerByClientID(s.spec.clientID);
      const a = (agg[s.spec.group] ??= emptyAgg());
      a.entries++;
      const alive = Boolean(me && me.isAlive());
      if (alive) a.alive++;
      const landPct = me ? (me.numTilesOwned() / Math.max(1, game.numLandTiles())) * 100 : 0;
      a.landSum += landPct;
      const rIdx = me ? ranked.findIndex((p: any) => p.id() === me.id()) : -1;
      a.rankSum += rIdx >= 0 ? rIdx + 1 : ranked.length + 1;
      const isConq = Boolean(me && winner && typeof winner.id === "function" && winner.id() === me.id());
      const isWin = isConq || Boolean(me && topPlayer && topPlayer.id() === me.id());
      if (isWin) {
        a.wins++;
        winTag = `${s.spec.name}${isConq ? "(CONQ)" : "(#1)"} ${landPct.toFixed(1)}%`;
      }
      if (isConq) a.conquests++;
      const built = (ut: UnitType) => (me ? me.unitsConstructed(ut) : 0);
      a.fac += built(UnitType.Factory);
      a.sam += built(UnitType.SAMLauncher);
      a.silo += built(UnitType.MissileSilo);
      a.nuke += built(UnitType.AtomBomb) + built(UnitType.HydrogenBomb) + built(UnitType.MIRV);
      a.rustMsSum += s.rustMs;
      a.calls += s.calls;
    }

    const perGrp = Object.keys(agg)
      .map((g) => {
        const mines = sessions.filter((s) => s.spec.group === g);
        const lands = mines.map((s) => {
          const me = game.playerByClientID(s.spec.clientID);
          return me ? ((me.numTilesOwned() / Math.max(1, game.numLandTiles())) * 100).toFixed(0) + "%" : "0%";
        });
        return `${g}=[${lands.join(",")}]`;
      })
      .join(" | ");
    console.log(`  ${map.padEnd(13)} t=${String(game.ticks()).padStart(4)} | WIN=${winTag.padEnd(26)} | ${perGrp}`);
  } finally {
    console.warn = origWarn;
    for (const s of sessions) s.brain.close();
  }
}

async function main() {
  const opts = parseArgs();
  const maps = [
    "Pangaea",
    "World",
    "Britannia",
    "Europe",
    "Africa",
    "Balkans",
    "Japan",
    "France",
    "NorthAmerica",
    "Asia",
    "Australia",
    "BlackSea",
  ];
  const specs: ContestantSpec[] = [
    { group: "Titan", name: "Titan_1", clientID: "c-titan-1", weights: opts.v7t },
    { group: "Titan", name: "Titan_2", clientID: "c-titan-2", weights: opts.v7t },
    { group: "Fast", name: "Fast_1", clientID: "c-fast-1", weights: opts.v7m },
    { group: "Fast", name: "Fast_2", clientID: "c-fast-2", weights: opts.v7m },
    { group: "v6", name: "V6_1", clientID: "c-v6-1", weights: opts.v6 },
    { group: "v6", name: "V6_2", clientID: "c-v6-2", weights: opts.v6 },
  ];
  console.log(
    `=== Oscar-AI 6-Player Head-to-Head Arena inside real @openfront/engine (${maps.length} maps, npcs=${opts.npcs}) ===\n` +
      `    Titan=${path.basename(opts.v7t)} | Fast=${path.basename(opts.v7m)} | v6=${path.basename(opts.v6)}`,
  );
  const agg: Record<string, AggStats> = { Titan: emptyAgg(), Fast: emptyAgg(), v6: emptyAgg() };
  for (let i = 0; i < maps.length; i++) {
    await runArenaGame(maps[i], `ARENA_${i}_${maps[i].slice(0, 4).toUpperCase()}`, specs, opts, agg);
  }
  console.log("------------------------------------------------------------------------------------");
  for (const [g, a] of Object.entries(agg)) {
    const n = Math.max(1, a.entries);
    console.log(
      `  ${g.padEnd(6)} | Wins=${String(a.wins).padStart(2)}/${maps.length} (${((a.wins / maps.length) * 100).toFixed(1)}%, conq=${a.conquests}) ` +
        `| Alive=${a.alive}/${a.entries} | avgLand=${(a.landSum / n).toFixed(1)}% | avgRank=${(a.rankSum / n).toFixed(2)} ` +
        `| Fac=${(a.fac / n).toFixed(1)} SAM=${(a.sam / n).toFixed(1)} Silo=${(a.silo / n).toFixed(1)} Nuke=${(a.nuke / n).toFixed(1)} ` +
        `| rust=${(a.rustMsSum / Math.max(1, a.calls)).toFixed(2)}ms`,
    );
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
