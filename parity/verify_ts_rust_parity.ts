/**
 * Side-by-side parity verification between OpenFrontIO's canonical TypeScript `@openfront/engine`
 * and our native Rust simulator (`crates/front-sim`, binary `front_sim_parity`).
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { rustBinaryPath } from "../server/platform.ts";

import { EngineConfig } from "../vendor/OpenFrontIO/packages/engine/src/configuration/EngineConfig.ts";
import { Difficulty, GameMode, GameType, PlayerType, TerrainType, UnitType } from "../vendor/OpenFrontIO/packages/engine-api/src/game/GameTypes.ts";
import { genTerrainFromBin } from "../vendor/OpenFrontIO/packages/engine-lib/src/game/TerrainMapLoader.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const mapDir = path.join(repoRoot, "vendor/OpenFrontIO/resources/maps/pangaea");
const rustBin = rustBinaryPath(repoRoot, "front_sim_parity");

function assertClose(label: string, actual: number, expected: number, relTol = 1e-4, absTol = 1e-4) {
  const diff = Math.abs(actual - expected);
  const tol = Math.max(absTol, Math.abs(expected) * relTol);
  if (diff > tol) {
    throw new Error(`PARITY FAIL [${label}]: rust=${actual}, ts=${expected}, diff=${diff} > tol=${tol}`);
  }
  console.log(`  [OK] ${label}: rust=${actual.toFixed ? actual.toFixed(6) : actual} vs ts=${expected.toFixed ? expected.toFixed(6) : expected}`);
}

async function main() {
  console.log("=== OpenFrontIO TypeScript <-> Rust Simulator Parity Verification ===");

  // 1. Run Rust parity CLI on pangaea map.bin (exact full scale = 1.0)
  const rustOutOpenFront = JSON.parse(
    execFileSync(rustBin, ["--map-dir", mapDir, "--variant", "map", "--ruleset", "openfront"], {
      encoding: "utf-8",
    }),
  );
  const rustOutFrontWars = JSON.parse(
    execFileSync(rustBin, ["--map-dir", mapDir, "--variant", "map", "--ruleset", "frontwars"], {
      encoding: "utf-8",
    }),
  );

  // 2. Load exact map via OpenFrontIO's own TS TerrainMapLoader
  const manifest = JSON.parse(fs.readFileSync(path.join(mapDir, "manifest.json"), "utf-8"));
  const mapBin = new Uint8Array(fs.readFileSync(path.join(mapDir, "map.bin")));
  const tsMap = await genTerrainFromBin(manifest.map, mapBin);

  assertClose("Map width", rustOutOpenFront.map_width, tsMap.width(), 0, 0);
  assertClose("Map height", rustOutOpenFront.map_height, tsMap.height(), 0, 0);
  assertClose("Map num_land_tiles", rustOutOpenFront.num_land_tiles, tsMap.numLandTiles(), 0, 0);

  // 3. Instantiate OpenFrontIO's EngineConfig & verify exact formulas!
  const cfg = new EngineConfig(
    {
      gameMap: "Pangaea" as any,
      gameMode: GameMode.FFA,
      gameType: GameType.Singleplayer,
      difficulty: Difficulty.Hard,
      bots: 0,
      infiniteGold: false,
      infiniteTroops: false,
      instantBuild: false,
      donateGold: true,
      donateTroops: true,
      randomSpawn: false,
    } as any,
    false,
  );

  // Verify maxTroops & troop growth trajectory over 200 ticks!
  const mockPlayer = (tiles: number, troops: number, cities = 0) => ({
    type: () => PlayerType.Human,
    numTilesOwned: () => tiles,
    troops: () => troops,
    isLobbyCreator: () => false,
    units: (ut: UnitType) =>
      ut === UnitType.City
        ? Array.from({ length: cities }, () => ({ isUnderConstruction: () => false, level: () => 1 }))
        : [],
    unitsOwned: () => 0,
    unitsConstructed: () => 0,
  });

  const tsMaxT0 = cfg.maxTroops(mockPlayer(rustOutOpenFront.p1_initial_tiles, 25000) as any);
  assertClose("maxTroops(t=0)", rustOutOpenFront.p1_max_troops_t0, tsMaxT0, 1e-6, 1e-3);

  // Exact tick-by-tick troop & gold integration in TS
  let tsTroops = 25000;
  let tsGold = 0;
  let tsTroops100 = 0;
  for (let t = 1; t <= 200; t++) {
    const inc = cfg.troopIncreaseRate(mockPlayer(rustOutOpenFront.p1_initial_tiles, tsTroops) as any);
    tsTroops = Math.min(Math.floor(tsTroops + inc), tsMaxT0);
    tsGold += Number(cfg.goldAdditionRate(mockPlayer(rustOutOpenFront.p1_initial_tiles, tsTroops) as any));
    if (t === 100) tsTroops100 = tsTroops;
  }
  assertClose("troops(t=100)", rustOutOpenFront.p1_troops_t100, tsTroops100, 1e-3, 5);
  assertClose("troops(t=200)", rustOutOpenFront.p1_troops_t200, tsTroops, 1e-3, 10);
  assertClose("gold(t=200)", rustOutOpenFront.p1_gold_t200, tsGold, 0, 0);
  if (rustOutOpenFront.p1_tiles_after_tn_expand <= rustOutOpenFront.p1_initial_tiles) {
    throw new Error(`PARITY FAIL [TN expand]: tiles did not grow (${rustOutOpenFront.p1_tiles_after_tn_expand} <= ${rustOutOpenFront.p1_initial_tiles})`);
  }
  console.log(`  [OK] TN expand (100 ticks): ${rustOutOpenFront.p1_initial_tiles} -> ${rustOutOpenFront.p1_tiles_after_tn_expand} tiles`);

  // Verify SAM ranges (levels 1..5)
  for (let lvl = 1; lvl <= 5; lvl++) {
    assertClose(`OF SAM range lvl=${lvl}`, rustOutOpenFront.sam_ranges[lvl - 1], cfg.samRange(lvl), 1e-6, 1e-6);
    assertClose(`FW SAM range lvl=${lvl}`, rustOutFrontWars.sam_ranges[lvl - 1], 70.0, 1e-6, 1e-6);
  }

  // Verify exact attackLogic on Plains PvP AND Mountain + Defense Post!
  const tsPlains = cfg.attackLogic({
    terrain: TerrainType.Plains,
    attackTroops: 50_000,
    attacker: { type: PlayerType.Human, numTiles: 10_000 },
    defender: {
      type: PlayerType.Human,
      numTiles: 10_000,
      troops: 50_000,
      isTraitor: false,
      isDisconnectedTeammate: false,
    },
    defenderHasDefensePost: false,
    falloutRatio: null,
    borderSize: 40,
  });
  assertClose("OF attackLogic(Plains).attackerTroopLoss", rustOutOpenFront.attack_logic_plains_pvp[0], tsPlains.attackerTroopLoss, 1e-4, 1e-4);
  assertClose("OF attackLogic(Plains).defenderTroopLoss", rustOutOpenFront.attack_logic_plains_pvp[1], tsPlains.defenderTroopLoss, 1e-6, 1e-6);
  assertClose("OF attackLogic(Plains).tickFraction", rustOutOpenFront.attack_logic_plains_pvp[2], tsPlains.tickFraction, 1e-4, 1e-6);
  assertClose("FW(FRONTWARS_RULES=1) attackLogic(Plains).attackerTroopLoss", rustOutFrontWars.attack_logic_plains_pvp[0], tsPlains.attackerTroopLoss, 1e-4, 1e-4);
  assertClose("FW(FRONTWARS_RULES=1) attackLogic(Plains).tickFraction", rustOutFrontWars.attack_logic_plains_pvp[2], tsPlains.tickFraction, 1e-4, 1e-6);

  const tsMtnDp = cfg.attackLogic({
    terrain: TerrainType.Mountain,
    attackTroops: 50_000,
    attacker: { type: PlayerType.Human, numTiles: 10_000 },
    defender: {
      type: PlayerType.Human,
      numTiles: 10_000,
      troops: 50_000,
      isTraitor: false,
      isDisconnectedTeammate: false,
    },
    defenderHasDefensePost: true,
    falloutRatio: null,
    borderSize: 40,
  });
  assertClose("OF attackLogic(Mtn+DP).attackerTroopLoss", rustOutOpenFront.attack_logic_mountain_dp[0], tsMtnDp.attackerTroopLoss, 1e-4, 1e-4);
  assertClose("OF attackLogic(Mtn+DP).tickFraction", rustOutOpenFront.attack_logic_mountain_dp[2], tsMtnDp.tickFraction, 1e-4, 1e-6);

  // Verify cost scaling differences between OpenFront (shared Port+Factory pool, escalating MIRV) and FrontWars (separate pools, flat 35M MIRV)
  const expectedOfPorts = [250_000, 500_000, 1_000_000, 1_000_000]; // 1 factory already built!
  const expectedFwPorts = [125_000, 250_000, 500_000, 1_000_000]; // separate pool in FW!
  for (let i = 0; i < 4; i++) {
    assertClose(`OF Port cost after 1 Factory (n=${i})`, rustOutOpenFront.port_costs_after_factory[i], expectedOfPorts[i], 0, 0);
    assertClose(`FW Port cost after 1 Factory (n=${i})`, rustOutFrontWars.port_costs_after_factory[i], expectedFwPorts[i], 0, 0);
  }
  assertClose("OF MIRV cost #0", rustOutOpenFront.mirv_costs[0], 25_000_000, 0, 0);
  assertClose("OF MIRV cost #1", rustOutOpenFront.mirv_costs[1], 40_000_000, 0, 0);
  assertClose("FW MIRV cost #0", rustOutFrontWars.mirv_costs[0], 35_000_000, 0, 0);
  assertClose("FW MIRV cost #1", rustOutFrontWars.mirv_costs[1], 35_000_000, 0, 0);

  // Verify newly added deep-parity mechanics against OpenFrontIO TS EngineConfig & FrontWars specs
  const tsOvercapMax = cfg.maxTroops(mockPlayer(10_000, 100_000) as any);
  const tsOvercapRate = cfg.troopIncreaseRate(mockPlayer(10_000, tsOvercapMax * 1.25) as any);
  assertClose("OF overcap troop decay rate (1.25x max)", rustOutOpenFront.overcap_troop_rate, tsOvercapRate, 1e-4, 1e-4);

  // OpenFront dynamic SAM range ramp mid-point (lvl 2->3 at 22/45 ticks) vs FrontWars constant 70
  const r2 = cfg.samRange(2);
  const r3 = cfg.samRange(3);
  const expectedDynMid = r2 + (r3 - r2) * (22 / 45);
  assertClose("OF dynamicSamRange mid-upgrade (22/45)", rustOutOpenFront.dynamic_sam_range_mid, expectedDynMid, 1e-6, 1e-6);
  assertClose("FW dynamicSamRange (constant 70)", rustOutFrontWars.dynamic_sam_range_mid, 70.0, 1e-6, 1e-6);

  // OpenFront trainSaturation(0, 5, 12, 30) & FrontWars vs OpenFront train gold (Factory flat vs City lvl+1)
  const satInputs = [0, 5, 12, 30];
  for (let i = 0; i < satInputs.length; i++) {
    assertClose(`OF trainSaturation(${satInputs[i]})`, rustOutOpenFront.train_saturation_samples[i], cfg.trainSaturation(satInputs[i]), 1e-6, 1e-6);
  }
  // Both OpenFront & FRONTWARS_RULES=1 on @openfront/engine share identical trainGold (10k self)
  assertClose("FW(FRONTWARS_RULES=1) trainGold(City lvl=3, self)", rustOutFrontWars.train_gold_city_lvl3_self, 10_000, 0, 0);
  assertClose("FW(FRONTWARS_RULES=1) trainGold(Factory lvl=3, self)", rustOutFrontWars.train_gold_factory_lvl3_self, 10_000, 0, 0);
  assertClose("OF trainGold(City lvl=3, self)", rustOutOpenFront.train_gold_city_lvl3_self, 10_000, 0, 0);

  // Iterative exponential nuke troop decay (losing 20% of tiles -> 0.8^5 = 0.32768 remaining!)
  let tsNukeTroops = 100_000;
  for (let i = 0; i < 2_000; i++) {
    tsNukeTroops -= (5 * tsNukeTroops) / (10_000 - i);
  }
  assertClose("Nuke exponential troop decay (20% tiles lost)", rustOutOpenFront.nuke_decay_atom_20pct, tsNukeTroops, 2e-3, 50);

  console.log("=== ALL TS <-> RUST PARITY CHECKS PASSED! ===");
}

main();
