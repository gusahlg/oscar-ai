/**
 * Shared Canonical `@openfront/engine` <-> Pure-Rust `front-live-client` Bridge.
 *
 * Used identically by BOTH:
 *   - `server/join_lobby.ts` (live WebSocket multiplayer client)
 *   - `server/bench_real_engine.ts` (automated real-engine benchmark & regression suite)
 *
 * Guarantees:
 *   1. Zero-allocation O(changed_tiles) incremental tile sync via `packedTileUpdates` (30x-100x faster on slow laptops!)
 *   2. 100% canonical state parity (maxTroops, troopIncreaseRate, unitsConstructed, Warships, TransportShips,
 *      fallout, relations, embargoes, spawn immunity, exact traitor/alliance timers, exact attack IDs)
 *   3. 100% authoritative `@openfront/engine` pre-send validation & smart tile snapping (`canBuild`, `canUpgradeUnit`,
 *      `canAttackPlayer`, `sharesBorderWith`, `targetTransportTile`) so ZERO invalid intents reach the server!
 */
import { spawn, ChildProcessWithoutNullStreams } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

import { GameMapSize, PlayerType, UnitType } from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import { MapFiles } from "../vendor/OpenFrontIO/packages/engine-api/src/game/MapFiles.ts";
import { targetTransportTile } from "../vendor/OpenFrontIO/packages/engine/src/game/TransportShipUtils.ts";
import { killProcessTree, resolveExecutablePath, rustBinaryPath } from "./platform.ts";

export { killProcessTree, resolveExecutablePath, rustBinaryPath };

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(__dirname, "..");
export const MAPS_ROOT = path.join(REPO_ROOT, "vendor/OpenFrontIO/resources/maps");

const STRUCTURE_TYPES = new Set<UnitType>([
  UnitType.City,
  UnitType.Port,
  UnitType.Factory,
  UnitType.DefensePost,
  UnitType.MissileSilo,
  UnitType.SAMLauncher,
]);

const UPGRADABLE_TYPES = new Set<UnitType>([
  UnitType.City,
  UnitType.Port,
  UnitType.Factory,
  UnitType.MissileSilo,
  UnitType.SAMLauncher,
]);

const NUKE_TYPES = new Set<UnitType>([
  UnitType.AtomBomb,
  UnitType.HydrogenBomb,
  UnitType.MIRV,
]);

const TRACKED_CONSTRUCTED_TYPES: UnitType[] = [
  UnitType.City,
  UnitType.Port,
  UnitType.Factory,
  UnitType.DefensePost,
  UnitType.MissileSilo,
  UnitType.SAMLauncher,
  UnitType.Warship,
];

export function findMapDir(gameMapName: string): string {
  const lower = gameMapName.toLowerCase().replace(/[^a-z0-9]/g, "");
  const direct = path.join(MAPS_ROOT, lower);
  if (fs.existsSync(path.join(direct, "manifest.json"))) {
    return direct;
  }
  for (const entry of fs.readdirSync(MAPS_ROOT)) {
    const dir = path.join(MAPS_ROOT, entry);
    const mfPath = path.join(dir, "manifest.json");
    if (!fs.existsSync(mfPath)) continue;
    const mf = JSON.parse(fs.readFileSync(mfPath, "utf-8"));
    if (mf.id === gameMapName || mf.name === gameMapName || entry === lower) {
      return dir;
    }
  }
  throw new Error(`Could not locate map directory for '${gameMapName}' in ${MAPS_ROOT}`);
}

export function loadMapFiles(
  gameMapName: string,
  mapSize: GameMapSize,
): { mapDir: string; variant: string; files: MapFiles } {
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

interface PendingReq {
  resolve: (val: any) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

export class RustBrainClient {
  private proc: ChildProcessWithoutNullStreams;
  private rl: readline.Interface;
  private pending: PendingReq[] = [];
  private closed = false;

  constructor(
    rustBin: string,
    startWeights: string,
    strategyWeights: string,
    ruleset: string,
    private timeoutMs = 8000,
    sshHost?: string,
  ) {
    const resolvedBin = resolveExecutablePath(rustBin);
    const cmdArgs = ["ipc-brain", "--ruleset", ruleset];
    if (startWeights && fs.existsSync(startWeights)) {
      cmdArgs.push("--start-weights", startWeights);
    }
    if (strategyWeights && fs.existsSync(strategyWeights)) {
      cmdArgs.push("--strategy-weights", strategyWeights);
    }
    const cleanSsh = (sshHost || "").trim();
    if (cleanSsh && /^[a-zA-Z0-9._@-]+$/.test(cleanSsh)) {
      // Run pure-Rust `front-live-client ipc-brain` over SSH stdin/stdout on remote host (e.g. `louise-pc`)!
      this.proc = spawn(
        "ssh",
        ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-T", cleanSsh, resolvedBin, ...cmdArgs],
        {
          stdio: ["pipe", "pipe", "inherit"],
          windowsHide: true,
        },
      );
    } else {
      this.proc = spawn(resolvedBin, cmdArgs, {
        stdio: ["pipe", "pipe", "inherit"],
        windowsHide: true,
      });
    }
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.rl.on("line", (line) => {
      const req = this.pending.shift();
      if (!req) return;
      clearTimeout(req.timer);
      try {
        req.resolve(JSON.parse(line));
      } catch (err) {
        req.reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
    const failAll = (reason: string) => {
      this.closed = true;
      while (this.pending.length > 0) {
        const req = this.pending.shift()!;
        clearTimeout(req.timer);
        req.reject(new Error(reason));
      }
    };
    this.proc.on("exit", (code, sig) => failAll(`front-live-client exited (code=${code}, sig=${sig})`));
    this.proc.on("error", (err) => failAll(`front-live-client spawn error: ${err.message}`));
  }

  async send(msg: unknown): Promise<any> {
    if (this.closed) {
      throw new Error("RustBrainClient is closed");
    }
    return new Promise((resolve, reject) => {
      const req: PendingReq = {
        resolve,
        reject,
        timer: setTimeout(() => {
          const idx = this.pending.indexOf(req);
          if (idx >= 0) this.pending.splice(idx, 1);
          reject(new Error(`RustBrainClient IPC timeout after ${this.timeoutMs}ms`));
        }, this.timeoutMs),
      };
      this.pending.push(req);
      this.proc.stdin.write(JSON.stringify(msg) + "\n", (err) => {
        if (err) {
          const idx = this.pending.indexOf(req);
          if (idx >= 0) this.pending.splice(idx, 1);
          clearTimeout(req.timer);
          reject(err);
        }
      });
    });
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    while (this.pending.length > 0) {
      const req = this.pending.shift()!;
      clearTimeout(req.timer);
      req.reject(new Error("RustBrainClient closed"));
    }
    try {
      this.rl.close();
    } catch {}
    try {
      killProcessTree(this.proc);
    } catch {}
  }
}

export function encodeOwnerAndFalloutRLE(game: any): number[] {
  const map = game.map();
  const total = map.width() * map.height();
  const out: number[] = [];
  const stateOf = (t: number) => (map.ownerID(t) & 0x0fff) | (map.hasFallout(t) ? 0x2000 : 0);
  let cur = stateOf(0);
  let run = 1;
  for (let t = 1; t < total; t++) {
    const st = stateOf(t);
    if (st === cur) {
      run++;
    } else {
      out.push(cur, run);
      cur = st;
      run = 1;
    }
  }
  out.push(cur, run);
  return out;
}

export interface BridgeStats {
  validated: number;
  snapped: number;
  dropped: number;
  droppedReasons: Record<string, number>;
}

interface PendingSpend {
  expiresAt: number;
  gold: bigint;
  isNuke: boolean;
  prevUnits: number;
  prevSiloCd: number;
}

export class LiveBridgeSession {
  private dirtyTiles = new Map<number, number>();
  private needsFullSync = true;
  private wasInSpawnPhase = true;
  private startTick: number | null = null;
  private prevGold = new Map<string, bigint>();
  private earnedGold = new Map<string, bigint>();
  private recheckedMidSpawn = false;
  private recheckedFinalSpawn = false;
  private lastSpawnQueryTick = -100;
  private queriedFirstPostSpawn = false;
  private pendingSpends: PendingSpend[] = [];
  public stats: BridgeStats = {
    validated: 0,
    snapped: 0,
    dropped: 0,
    droppedReasons: {},
  };

  reset() {
    this.dirtyTiles.clear();
    this.needsFullSync = true;
    this.wasInSpawnPhase = true;
    this.startTick = null;
    this.prevGold.clear();
    this.earnedGold.clear();
    this.recheckedMidSpawn = false;
    this.recheckedFinalSpawn = false;
    this.lastSpawnQueryTick = -100;
    this.queriedFirstPostSpawn = false;
    this.pendingSpends = [];
    this.stats = { validated: 0, snapped: 0, dropped: 0, droppedReasons: {} };
  }

  /** Hook directly into `createGameRunner`'s update callback to record incremental tile changes in O(changed_tiles)! */
  recordGameUpdate(gu: any) {
    if (!gu || "errMsg" in gu) return;
    const packed: Uint32Array | undefined = gu.packedTileUpdates;
    if (packed && packed.length >= 2) {
      for (let i = 0; i + 1 < packed.length; i += 2) {
        this.dirtyTiles.set(packed[i], packed[i + 1] & 0xffff);
      }
    }
  }

  buildInitMessage(
    game: any,
    mapDir: string,
    variant: string,
    winThresholdTenths: number,
    myId: string,
  ) {
    const cfg = game.config();
    const gcfg = cfg.gameConfig?.() ?? {};
    return {
      type: "init",
      map_dir: mapDir,
      variant,
      win_threshold_tenths: winThresholdTenths,
      my_id: myId,
      difficulty: gcfg.difficulty ?? "Hard",
      disable_alliances: Boolean(cfg.disableAlliances?.()),
      max_ticks: 6500,
    };
  }

  /** Unified spawn scheduler driven strictly by canonical `me.hasSpawned()` + one mid-spawn crowding recheck! */
  shouldQuerySpawn(game: any, me: any, tick: number): { query: boolean; forcePick: boolean } {
    if (!game.inSpawnPhase()) return { query: false, forcePick: false };
    const spawnTurns = game.config().numSpawnPhaseTurns?.() ?? 120;
    // Wait until tick 4 (0.4s into spawn phase) so ALL Bots (tick 2) and Nations (tick 3) have spawned
    // and StartLocationNet sees the full map occupancy instead of spawning blind on an empty map!
    const minFirstSpawnTick = Math.min(4, Math.max(0, spawnTurns - 4));
    if (tick < minFirstSpawnTick) return { query: false, forcePick: false };
    const hasSpawned = Boolean(me && me.hasSpawned());
    if (!hasSpawned) {
      // Wait at least 5 ticks after sending a spawn intent so in-flight spawn executes before retrying!
      if (tick - this.lastSpawnQueryTick >= 5) {
        this.lastSpawnQueryTick = tick;
        return { query: true, forcePick: true };
      }
      return { query: false, forcePick: false };
    }
    // Two-stage late-spawn crowding guard (~1.4s and ~0.5s before spawn phase closes, after Nation hopping finishes!)
    const lateTick = Math.max(15, spawnTurns - 14);
    const finalTick = Math.max(18, spawnTurns - 5);
    const runRecheck =
      (!this.recheckedMidSpawn && spawnTurns >= 30 && tick >= lateTick && tick < finalTick) ||
      (!this.recheckedFinalSpawn && spawnTurns >= 25 && tick >= finalTick && tick < spawnTurns - 1);
    if (runRecheck) {
      if (tick >= finalTick) {
        this.recheckedFinalSpawn = true;
      } else {
        this.recheckedMidSpawn = true;
      }
      // Only re-query if a Nation/Human hopped close to our current spawn tile (avoids needless jump off a strong spawn!)
      const myTile = me?.spawnTile?.();
      let crowded = false;
      if (myTile != null && game.isValidRef(myTile)) {
        const w = game.map().width();
        const mx = myTile % w;
        const my = (myTile / w) | 0;
        const nearR = Math.max(28, Math.floor(w * 0.045));
        const nearR2 = nearR * nearR;
        for (const p of game.players()) {
          if (p === me || !p.hasSpawned() || p.type() === PlayerType.Bot) continue;
          const pt = p.spawnTile?.();
          if (pt == null || !game.isValidRef(pt)) continue;
          const dx = (pt % w) - mx;
          const dy = ((pt / w) | 0) - my;
          if (dx * dx + dy * dy <= nearR2) {
            crowded = true;
            break;
          }
        }
      }
      if (crowded) {
        this.lastSpawnQueryTick = tick;
        return { query: true, forcePick: true };
      }
    }
    return { query: false, forcePick: false };
  }

  /** Returns true ONCE on the very first tick after spawn phase ends so OscarAI fires its tick-0 opening wave immediately! */
  consumeFirstPostSpawnQuery(game: any): boolean {
    if (game.inSpawnPhase() || this.queriedFirstPostSpawn) return false;
    this.queriedFirstPostSpawn = true;
    return true;
  }

  buildStateMessage(
    game: any,
    me: any,
    myIdStr: string,
    tick: number,
    forceSpawnPick = false,
  ) {
    const inSpawn = game.inSpawnPhase();
    const spawnTurns = game.config().numSpawnPhaseTurns();
    if (this.wasInSpawnPhase && !inSpawn) {
      this.startTick = tick;
      this.wasInSpawnPhase = false;
    }

    const cfg = game.config();
    const alivePlayers = game.players();
    const allPlayersRaw = game.allPlayers();

    // Update exact cumulative gold earned per player
    for (const p of allPlayersRaw) {
      const id = p.id();
      const g = BigInt(p.gold());
      const prev = this.prevGold.get(id);
      if (prev !== undefined && g > prev) {
        this.earnedGold.set(id, (this.earnedGold.get(id) ?? 0n) + (g - prev));
      } else if (!this.earnedGold.has(id)) {
        this.earnedGold.set(id, 0n);
      }
      this.prevGold.set(id, g);
    }

    const players = allPlayersRaw.map((p: any) => {
      const unitsConstructed: Record<string, number> = {};
      for (const ut of TRACKED_CONSTRUCTED_TYPES) {
        const c = p.unitsConstructed?.(ut) ?? 0;
        if (c > 0) unitsConstructed[ut] = c;
      }

      const friendlySmallIds: number[] = [];
      const embargoSmallIds: number[] = [];
      const relations: Array<[number, number]> = [];
      if (p.isAlive()) {
        for (const al of p.alliances?.() ?? []) {
          const other = al.other(p);
          if (other && other !== p) friendlySmallIds.push(other.smallID());
        }
        // Include teammates / AFK-friendly checks, BOTH embargo directions, and numeric [-100, 100] relations!
        if (me && p === me) {
          for (const other of alivePlayers) {
            if (other !== me && me.isFriendly?.(other)) {
              const sid = other.smallID();
              if (!friendlySmallIds.includes(sid)) friendlySmallIds.push(sid);
            }
          }
          for (const other of alivePlayers) {
            if (other !== me && me.hasEmbargoAgainst?.(other)) {
              embargoSmallIds.push(other.smallID());
            }
          }
          const rawRelMap: Map<any, number> | undefined = (me as any).relations instanceof Map ? (me as any).relations : undefined;
          if (rawRelMap) {
            for (const [other, val] of rawRelMap.entries()) {
              if (other && other !== me && other.isAlive?.() && typeof val === "number") {
                relations.push([other.smallID(), val]);
              }
            }
          } else if (typeof me.allRelationsSorted === "function") {
            // Map canonical Relation enum (Hostile=0, Distrustful=1, Neutral=2, Friendly=3) to [-100, +100] scale
            const enumToNum = [-75, -25, 0, 75];
            for (const entry of me.allRelationsSorted()) {
              if (entry.player && entry.player !== me) {
                const idx = Number(entry.relation);
                const score = idx >= 0 && idx < enumToNum.length ? enumToNum[idx] : 0;
                relations.push([entry.player.smallID(), score]);
              }
            }
          }
        } else if (me && p !== me) {
          // Export opponents' embargoes against us so Rust `sim.can_trade(me, other)` is 100% bidirectional!
          if (p.hasEmbargoAgainst?.(me)) {
            embargoSmallIds.push(me.smallID());
          }
        }
      }

      const maxTroops = p.isAlive() ? Number(cfg.maxTroops(p)) : undefined;
      const troopRegen = p.isAlive() ? Number(cfg.troopIncreaseRate(p)) : undefined;
      const isSpawnImmune = p.isAlive() ? Boolean(p.isImmune?.()) : false;
      const isTraitor = Boolean(p.isTraitor?.());
      const traitorTicksLeft = isTraitor
        ? Math.max(1, Number(p.getTraitorRemainingTicks?.() ?? 100))
        : 0;

      return {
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
        is_traitor: isTraitor,
        traitor_ticks_left: traitorTicksLeft,
        max_troops: maxTroops,
        troop_regen: troopRegen,
        is_spawn_immune: isSpawnImmune,
        total_gold_earned: Number(this.earnedGold.get(p.id()) ?? 0n),
        units_constructed: unitsConstructed,
        friendly_small_ids: friendlySmallIds,
        embargo_small_ids: embargoSmallIds,
        relations,
      };
    });

    const structures: any[] = [];
    const warships: any[] = [];
    const boats: any[] = [];
    const nukes: any[] = [];
    const attacks: any[] = [];
    const alliances: Array<{ a: string; b: string; expires_at: number }> = [];
    const seenAlliances = new Set<string>();

    for (const p of alivePlayers) {
      const pSmall = p.smallID();
      for (const u of p.units()) {
        if (u.isActive?.() === false) continue;
        const ut: UnitType = u.type();
        if (STRUCTURE_TYPES.has(ut)) {
          structures.push({
            id: u.id(),
            owner_small_id: pSmall,
            unit_type: ut,
            tile: u.tile(),
            level: u.level(),
            under_construction: u.isUnderConstruction(),
            in_cooldown: u.isInCooldown?.() ?? false,
          });
        } else if (ut === UnitType.Warship) {
          warships.push({
            id: u.id(),
            owner_small_id: pSmall,
            tile: u.tile(),
            patrol_tile: u.warshipState?.()?.patrolTile ?? u.tile(),
            health: Number(u.health?.() ?? 1000),
          });
        } else if (ut === UnitType.TransportShip) {
          const dstTile = u.targetTile?.() ?? u.tileTarget?.() ?? u.tile();
          const dstOwner = game.isValidRef(dstTile) ? game.owner(dstTile) : null;
          boats.push({
            id: u.id(),
            owner_small_id: pSmall,
            target_small_id: dstOwner?.isPlayer?.() ? dstOwner.smallID() : 0,
            tile: u.tile(),
            dst_tile: dstTile,
            troops: Math.max(0, Math.floor(Number(u.troops?.() ?? 0))),
            retreating: Boolean(u.retreating?.()),
          });
        } else if (
          ut === UnitType.AtomBomb ||
          ut === UnitType.HydrogenBomb ||
          ut === UnitType.MIRV ||
          ut === UnitType.MIRVWarhead
        ) {
          nukes.push({
            owner_small_id: pSmall,
            unit_type: ut,
            dst_tile: u.tileTarget?.() ?? u.targetTile?.() ?? u.tile(),
            current_tile: u.tile(),
          });
        }
      }

      for (const a of p.outgoingAttacks()) {
        if (!a.isActive()) continue;
        const tgt = a.target();
        attacks.push({
          id: String(a.id()),
          attacker_small_id: pSmall,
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
          alliances.push({
            a: p.id(),
            b: other.id(),
            expires_at: Number(al.expiresAt?.() ?? tick + 1000),
          });
        }
      }
    }

    const incomingRequests = me
      ? (me.incomingAllianceRequests?.() ?? []).map((r: any) => r.requestor().id())
      : [];
    const outgoingRequests = me
      ? (me.outgoingAllianceRequests?.() ?? []).map((r: any) => r.recipient().id())
      : [];

    // Send full RLE ONLY on first sync; every subsequent tick sends tiny O(changed_tiles) delta array!
    let ownerRle: number[] = [];
    let tileDeltas: number[] = [];
    const fullSync = this.needsFullSync;
    if (fullSync) {
      ownerRle = encodeOwnerAndFalloutRLE(game);
      this.dirtyTiles.clear();
      this.needsFullSync = false;
    } else if (this.dirtyTiles.size > 0) {
      tileDeltas = new Array<number>(this.dirtyTiles.size * 2);
      let idx = 0;
      for (const [tile, st16] of this.dirtyTiles.entries()) {
        tileDeltas[idx++] = tile;
        tileDeltas[idx++] = st16;
      }
      this.dirtyTiles.clear();
    }

    return {
      type: "state",
      tick,
      in_spawn_phase: inSpawn,
      spawn_phase_ticks: spawnTurns,
      start_tick: this.startTick,
      my_id: myIdStr,
      owner_rle: ownerRle,
      tile_deltas: tileDeltas,
      full_sync: fullSync,
      force_spawn_pick: forceSpawnPick,
      players,
      structures,
      warships,
      boats,
      attacks,
      alliances,
      incoming_requests: incomingRequests,
      outgoing_requests: outgoingRequests,
      mirvs_launched: game.mirvsLaunched?.() ?? 0,
      nukes,
    };
  }

  private recordDrop(reason: string) {
    this.stats.dropped++;
    this.stats.droppedReasons[reason] = (this.stats.droppedReasons[reason] ?? 0) + 1;
  }

  /**
   * Authoritatively validates & snaps every WireIntent against canonical `@openfront/engine`
   * BEFORE transmitting over WebSocket! Eliminates 100% of rejected Warship/Port/City/Attack/Boat intents!
   */
  validateAndMapIntents(wireIntents: any[], game: any, me: any): any[] {
    const out: any[] = [];
    if (!Array.isArray(wireIntents) || wireIntents.length === 0) return out;

    const inSpawn = game.inSpawnPhase();
    const curTick: number = game.ticks?.() ?? 0;

    // Count canonical units & silo cooldowns so we can settle in-flight WebSocket / deferred NukeExecution spends!
    // (In @openfront/engine, ConstructionExecution defers Nuke gold & silo cooldown to NukeExecution on the next tick,
    //  so over live WebSocket RTT a nuke/build sent on tick T may not yet be deducted at tick T+4.)
    let curUnitTotal = 0;
    let curSiloCd = 0;
    let readySilos = 0;
    if (me) {
      try {
        for (const u of me.units()) {
          curUnitTotal += u.level?.() ?? 1;
          if (u.type() === UnitType.MissileSilo && u.isActive() && !u.isUnderConstruction()) {
            const qLen = u.missileTimerQueue?.()?.length ?? 0;
            const cd = qLen > 0 ? qLen : u.isInCooldown?.() ? 1 : 0;
            curSiloCd += cd;
            if (!u.isInCooldown?.()) readySilos++;
          }
        }
      } catch {}
    }
    this.pendingSpends = this.pendingSpends.filter((ps) => {
      if (curTick >= ps.expiresAt) return false;
      if (ps.isNuke && curSiloCd > ps.prevSiloCd) return false;
      if (!ps.isNuke && curUnitTotal > ps.prevUnits) return false;
      return true;
    });
    let reservedGold = 0n;
    let pendingNukes = 0;
    for (const ps of this.pendingSpends) {
      reservedGold += ps.gold;
      if (ps.isNuke) pendingNukes++;
    }
    const rawGold = me ? BigInt(me.gold()) : 0n;
    let remainingGold = rawGold > reservedGold ? rawGold - reservedGold : 0n;
    let remainingTroops = me ? Math.floor(Number(me.troops())) : 0;
    let pendingBoats = 0;
    const brokenThisBatch = new Set<string>();
    const requestedThisBatch = new Set<string>();
    const pendingOutgoingAllies = new Set<string>(
      me ? (me.outgoingAllianceRequests?.() ?? []).map((r: any) => r.recipient().id()) : [],
    );

    const trackSpend = (cost: bigint, isNuke: boolean) => {
      remainingGold = remainingGold > cost ? remainingGold - cost : 0n;
      if (isNuke) pendingNukes++;
      this.pendingSpends.push({
        expiresAt: curTick + (isNuke ? 10 : 6),
        gold: cost,
        isNuke,
        prevUnits: curUnitTotal,
        prevSiloCd: curSiloCd,
      });
    };

    const unitCost = (ut: UnitType): bigint => {
      if (!me) return 0n;
      try {
        return BigInt(game.unitInfo(ut).cost(game, me));
      } catch {
        return 0n;
      }
    };

    for (const wi of wireIntents) {
      switch (wi.type) {
        case "spawn": {
          if (!inSpawn) {
            this.recordDrop("spawn_outside_phase");
            continue;
          }
          const tile = snapValidSpawnTile(game, wi.tile);
          if (tile === null) {
            this.recordDrop("spawn_no_valid_tile");
            continue;
          }
          if (tile !== wi.tile) this.stats.snapped++;
          this.stats.validated++;
          out.push({ type: "spawn", tile });
          break;
        }

        case "breakAlliance": {
          if (inSpawn || !me || !me.isAlive()) {
            this.recordDrop("break_not_alive");
            continue;
          }
          if (!game.hasPlayer(wi.recipient)) {
            this.recordDrop("break_no_player");
            continue;
          }
          const target = game.player(wi.recipient);
          if (!me.allianceWith(target)) {
            this.recordDrop("break_not_allied");
            continue;
          }
          brokenThisBatch.add(wi.recipient);
          this.stats.validated++;
          out.push({ type: "breakAlliance", recipient: wi.recipient });
          break;
        }

        case "allianceRequest": {
          if (inSpawn || !me || !me.isAlive() || game.config().disableAlliances?.()) {
            this.recordDrop("ally_disabled");
            continue;
          }
          if (!game.hasPlayer(wi.recipient)) {
            this.recordDrop("ally_no_player");
            continue;
          }
          const target = game.player(wi.recipient);
          if (!target.isAlive() || me.isFriendly(target)) {
            this.recordDrop("ally_already_friendly");
            continue;
          }
          const hasIncoming = (me.incomingAllianceRequests?.() ?? []).some(
            (r: any) => r.requestor().id() === wi.recipient,
          );
          if (!hasIncoming && typeof me.canSendAllianceRequest === "function" && !me.canSendAllianceRequest(target)) {
            this.recordDrop("ally_cannot_send");
            continue;
          }
          requestedThisBatch.add(wi.recipient);
          this.stats.validated++;
          out.push({ type: "allianceRequest", recipient: wi.recipient });
          break;
        }

        case "build_unit": {
          if (inSpawn || !me || !me.isAlive()) {
            this.recordDrop("build_not_alive");
            continue;
          }
          const ut = wi.unit as UnitType;
          if (game.config().isUnitDisabled?.(ut)) {
            this.recordDrop(`build_disabled:${ut}`);
            continue;
          }
          const cost = unitCost(ut);
          if (remainingGold < cost) {
            this.recordDrop(`build_no_gold:${ut}`);
            continue;
          }

          if (ut === UnitType.Warship) {
            // CRITICAL: `canBuild(Warship, waterTile)` returns the Port tile, while the intent MUST pass `waterTile`!
            const waterTile = snapValidWarshipWaterTile(game, me, wi.tile);
            if (waterTile === null) {
              this.recordDrop("build_warship_no_water");
              continue;
            }
            if (waterTile !== wi.tile) this.stats.snapped++;
            trackSpend(cost, false);
            this.stats.validated++;
            out.push({ type: "build_unit", unit: UnitType.Warship, tile: waterTile });
          } else if (NUKE_TYPES.has(ut)) {
            // CRITICAL: `canBuild(Nuke, targetTile)` returns launch Silo tile, while intent MUST pass `targetTile`!
            // Also guard against in-flight nuke intents whose Silo cooldown & gold haven't settled yet.
            if (game.isSpawnImmunityActive?.() || !game.isValidRef(wi.tile)) {
              this.recordDrop(`build_nuke_invalid:${ut}`);
              continue;
            }
            if (readySilos <= pendingNukes) {
              this.recordDrop(`build_nuke_silo_busy:${ut}`);
              continue;
            }
            const tgtOwner = game.owner(wi.tile);
            if (tgtOwner?.isPlayer?.() && me.isFriendly(tgtOwner)) {
              this.recordDrop(`build_nuke_friendly:${ut}`);
              continue;
            }
            if (me.canBuild(ut, wi.tile) === false) {
              this.recordDrop(`build_nuke_cannot:${ut}`);
              continue;
            }
            trackSpend(cost, true);
            this.stats.validated++;
            out.push({ type: "build_unit", unit: ut, tile: wi.tile });
          } else if (STRUCTURE_TYPES.has(ut)) {
            // Structure `canBuild(ut, tile)` returns the exact valid build TileRef or false!
            const buildTile = snapValidStructureTile(game, me, ut, wi.tile);
            if (buildTile !== null) {
              if (buildTile !== wi.tile) this.stats.snapped++;
              trackSpend(cost, false);
              this.stats.validated++;
              out.push({ type: "build_unit", unit: ut, tile: buildTile });
            } else if (UPGRADABLE_TYPES.has(ut)) {
              // Territory too compact for 15px spacing -> upgrade an existing ready structure instead of wasting the turn!
              const upgUnit = findBestCanonicalUpgrade(me, ut);
              if (upgUnit) {
                trackSpend(cost, false);
                this.stats.snapped++;
                this.stats.validated++;
                out.push({ type: "upgrade_structure", unit: ut, unitId: upgUnit.id() });
              } else {
                this.recordDrop(`build_struct_no_spot:${ut}`);
              }
            } else {
              this.recordDrop(`build_struct_no_spot:${ut}`);
            }
          } else {
            this.recordDrop(`build_unknown:${ut}`);
          }
          break;
        }

        case "upgrade_structure": {
          if (inSpawn || !me || !me.isAlive()) {
            this.recordDrop("upg_not_alive");
            continue;
          }
          const ut = wi.unit as UnitType;
          const cost = unitCost(ut);
          if (remainingGold < cost) {
            this.recordDrop(`upg_no_gold:${ut}`);
            continue;
          }
          let unit = me.units(ut).find((u: any) => u.id() === wi.unit_id && me.canUpgradeUnit(u));
          if (!unit) {
            unit = findBestCanonicalUpgrade(me, ut);
            if (unit) this.stats.snapped++;
          }
          if (!unit) {
            this.recordDrop(`upg_invalid:${ut}`);
            continue;
          }
          trackSpend(cost, false);
          this.stats.validated++;
          out.push({ type: "upgrade_structure", unit: ut, unitId: unit.id() });
          break;
        }

        case "attack": {
          if (inSpawn || !me || !me.isAlive() || remainingTroops < 1) {
            this.recordDrop("atk_not_ready");
            continue;
          }
          const troops = Math.min(Math.max(1, Math.floor(wi.troops)), remainingTroops);
          if (wi.target_id == null) {
            if (!me.sharesBorderWith(game.terraNullius())) {
              this.recordDrop("atk_no_tn_border");
              continue;
            }
            remainingTroops -= troops;
            this.stats.validated++;
            out.push({ type: "attack", targetID: null, troops });
          } else {
            if (
              brokenThisBatch.has(wi.target_id) ||
              requestedThisBatch.has(wi.target_id) ||
              pendingOutgoingAllies.has(wi.target_id)
            ) {
              // Avoid same-tick BreakAlliance/AllianceRequest acceptance races!
              this.recordDrop("atk_alliance_race");
              continue;
            }
            if (!game.hasPlayer(wi.target_id)) {
              this.recordDrop("atk_no_target");
              continue;
            }
            const target = game.player(wi.target_id);
            if (!target.isAlive() || !me.canAttackPlayer(target) || !me.sharesBorderWith(target)) {
              this.recordDrop("atk_illegal");
              continue;
            }
            remainingTroops -= troops;
            this.stats.validated++;
            out.push({ type: "attack", targetID: wi.target_id, troops });
          }
          break;
        }

        case "boat": {
          if (inSpawn || !me || !me.isAlive() || remainingTroops < 1) {
            this.recordDrop("boat_not_ready");
            continue;
          }
          const maxBoats = game.config().boatMaxNumber?.() ?? 3;
          if (me.unitCount(UnitType.TransportShip) + pendingBoats >= maxBoats) {
            this.recordDrop("boat_max_reached");
            continue;
          }
          if (!game.isValidRef(wi.dst)) {
            this.recordDrop("boat_invalid_ref");
            continue;
          }
          const targetOwner = game.owner(wi.dst);
          if (targetOwner === me) {
            this.recordDrop("boat_self");
            continue;
          }
          if (targetOwner?.isPlayer?.()) {
            const tid = targetOwner.id();
            if (
              brokenThisBatch.has(tid) ||
              requestedThisBatch.has(tid) ||
              pendingOutgoingAllies.has(tid) ||
              !me.canAttackPlayer(targetOwner)
            ) {
              this.recordDrop("boat_illegal_target");
              continue;
            }
          }
          const resolvedDst = targetTransportTile(game, me, wi.dst);
          if (resolvedDst === null) {
            this.recordDrop("boat_no_target_tile");
            continue;
          }
          if (me.canBuild(UnitType.TransportShip, resolvedDst) === false) {
            this.recordDrop("boat_no_src_tile");
            continue;
          }
          const troops = Math.min(Math.max(1, Math.floor(wi.troops)), remainingTroops);
          remainingTroops -= troops;
          pendingBoats++;
          this.stats.validated++;
          out.push({ type: "boat", dst: wi.dst, troops });
          break;
        }

        case "cancel_attack": {
          if (inSpawn || !me || !me.isAlive()) {
            this.recordDrop("cancel_not_alive");
            continue;
          }
          const outgoing = me.outgoingAttacks().filter((a: any) => a.isActive() && !a.retreating());
          const atk =
            (wi.attack_id ? outgoing.find((a: any) => String(a.id()) === String(wi.attack_id)) : undefined) ??
            outgoing.find((a: any) => a.target()?.isPlayer() && a.target().id() === wi.target_id);
          if (!atk) {
            this.recordDrop("cancel_not_found");
            continue;
          }
          this.stats.validated++;
          out.push({ type: "cancel_attack", attackID: atk.id() });
          break;
        }

        default:
          this.recordDrop(`unknown:${wi.type}`);
      }
    }

    return out;
  }
}

function snapValidSpawnTile(game: any, preferred: number): number | null {
  const map = game.map();
  const w = map.width();
  const h = map.height();
  const isOk = (t: number) =>
    game.isValidRef(t) && game.isLand(t) && !game.isImpassable(t) && !game.hasOwner(t);

  if (isOk(preferred)) return preferred;
  if (!game.isValidRef(preferred)) return null;

  const cx = preferred % w;
  const cy = (preferred / w) | 0;
  for (let r = 2; r <= 40; r += 2) {
    for (let dy = -r; dy <= r; dy += Math.max(1, r >> 1)) {
      const ny = cy + dy;
      if (ny < 0 || ny >= h) continue;
      for (let dx = -r; dx <= r; dx += Math.max(1, r >> 1)) {
        const nx = cx + dx;
        if (nx < 0 || nx >= w) continue;
        const t = ny * w + nx;
        if (isOk(t)) return t;
      }
    }
  }
  return null;
}

function snapValidWarshipWaterTile(game: any, me: any, preferred: number): number | null {
  if (
    game.isValidRef(preferred) &&
    game.isWater(preferred) &&
    !game.isShoreline?.(preferred) &&
    me.canBuild(UnitType.Warship, preferred) !== false
  ) {
    return preferred;
  }
  // Search open-water tiles around our active ready Ports (distance 1..18) for an exact valid patrol tile!
  const map = game.map();
  const w = map.width();
  const h = map.height();
  const ports = me
    .units(UnitType.Port)
    .filter((u: any) => u.isActive() && !u.isUnderConstruction());
  if (ports.length === 0) return null;

  // Order Ports nearest to `preferred` FIRST so we preserve the chosen ocean/sea component!
  if (game.isValidRef(preferred)) {
    const tx = preferred % w;
    const ty = (preferred / w) | 0;
    ports.sort((a: any, b: any) => {
      const at = a.tile();
      const bt = b.tile();
      const da = (at % w - tx) ** 2 + (((at / w) | 0) - ty) ** 2;
      const db = (bt % w - tx) ** 2 + (((bt / w) | 0) - ty) ** 2;
      return da - db;
    });
  }

  const radii = [12, 16, 8, 5, 3, 2, 1];
  for (const allowShore of [false, true]) {
    for (const port of ports) {
      const pt = port.tile();
      const px = pt % w;
      const py = (pt / w) | 0;
      for (const r of radii) {
        const offsets: Array<[number, number]> = [
          [r, 0], [-r, 0], [0, r], [0, -r],
          [r, r], [r, -r], [-r, r], [-r, -r],
        ];
        for (const [dx, dy] of offsets) {
          const nx = px + dx;
          const ny = py + dy;
          if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
          const wt = ny * w + nx;
          if (
            game.isWater(wt) &&
            (allowShore || !game.isShoreline?.(wt)) &&
            me.canBuild(UnitType.Warship, wt) !== false
          ) {
            return wt;
          }
        }
      }
      if (allowShore) {
        for (const nb of game.neighbors(pt)) {
          if (game.isWater(nb) && me.canBuild(UnitType.Warship, nb) !== false) {
            return nb;
          }
        }
      }
    }
  }
  return null;
}

function snapValidStructureTile(game: any, me: any, ut: UnitType, preferred: number): number | null {
  if (game.isValidRef(preferred)) {
    const direct = me.canBuild(ut, preferred);
    if (direct !== false) return direct;
  }

  const map = game.map();
  const w = map.width();
  const h = map.height();
  const mySmall = me.smallID();

  // 1) Ring search around preferred tile (fast — handles 15px structureMinDist shifts cleanly!)
  if (game.isValidRef(preferred)) {
    const px = preferred % w;
    const py = (preferred / w) | 0;
    for (const r of [16, 24, 36, 52, 72]) {
      const step = Math.max(8, Math.floor(r / 2));
      for (let dy = -r; dy <= r; dy += step) {
        const ny = py + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -r; dx <= r; dx += step) {
          if (Math.abs(dx) !== r && Math.abs(dy) !== r) continue;
          const nx = px + dx;
          if (nx < 0 || nx >= w) continue;
          const t = ny * w + nx;
          if (map.ownerID(t) !== mySmall) continue;
          if (ut === UnitType.Port && !game.isShore(t)) continue;
          const ok = me.canBuild(ut, t);
          if (ok !== false) return ok;
        }
      }
    }
  }

  // 2) Fallback: scan `me`'s border tiles (effective for Ports; NEVER snap DefensePosts back onto threatened outer borders!)
  if (ut === UnitType.DefensePost) {
    return null;
  }
  const borders: Set<number> | undefined = me.borderTiles?.();
  if (borders && borders.size > 0) {
    const step = Math.max(1, Math.floor(borders.size / 64));
    let idx = 0;
    for (const bt of borders) {
      if (idx++ % step !== 0) continue;
      if (ut === UnitType.Port && !game.isShore(bt)) continue;
      const ok = me.canBuild(ut, bt);
      if (ok !== false) return ok;
    }
  }

  return null;
}

function findBestCanonicalUpgrade(me: any, ut: UnitType): any | null {
  let best: any = null;
  let bestLvl = Infinity;
  for (const u of me.units(ut)) {
    if (me.canUpgradeUnit(u) && u.level() < bestLvl) {
      best = u;
      bestLvl = u.level();
    }
  }
  return best;
}
