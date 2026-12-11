use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use front_ai_core::{
    execute_strategy_decision_with_state, extract_start_features_from_sim, AgentRuntimeState,
    FrontAiAgent, SamplingConfig,
};
use front_sim::{
    Difficulty, GameAction, GameMap, GameSim, OpponentStyle, PlayerBuffs, PlayerId, PlayerType,
    Ruleset, ScriptedBot, SimConfig, TransportBoat, UnitType, WarshipUnit,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "front-live-client", about = "Pure-Rust FrontWars/OpenFront AI runner & live lobby brain")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run pure-Rust IPC brain reading lockstep snapshots from stdin (paired with server/live_bridge.ts)
    IpcBrain {
        #[arg(long)]
        start_weights: Option<PathBuf>,
        #[arg(long)]
        strategy_weights: Option<PathBuf>,
        #[arg(long, default_value = "frontwars")]
        ruleset: String,
        /// Force pure deterministic argmax (disables default AlphaStar min_p + temp sampling)
        #[arg(long, default_value_t = false)]
        greedy: bool,
        #[arg(long)]
        mil_temp: Option<f32>,
        #[arg(long)]
        ratio_temp: Option<f32>,
        #[arg(long)]
        econ_temp: Option<f32>,
        #[arg(long)]
        spc_temp: Option<f32>,
        #[arg(long)]
        min_p: Option<f32>,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Benchmark pure-Rust AI against Good / Expert / Buffed Expert opponents across maps
    Benchmark {
        #[arg(long)]
        map_dirs: Vec<PathBuf>,
        #[arg(long, default_value = "map16x")]
        variant: String,
        #[arg(long)]
        max_dim: Option<u32>,
        #[arg(long, default_value = "frontwars")]
        ruleset: String,
        #[arg(long, default_value_t = 2)]
        opponent_tier: u8,
        #[arg(long, default_value_t = 1.0)]
        opponent_buff: f64,
        #[arg(long, default_value_t = 6)]
        num_humans: usize,
        #[arg(long, default_value_t = 8)]
        num_bots: usize,
        #[arg(long, default_value_t = 50)]
        games: usize,
        #[arg(long, default_value_t = 5000)]
        max_ticks: u32,
        #[arg(long)]
        start_weights: Option<PathBuf>,
        #[arg(long)]
        strategy_weights: Option<PathBuf>,
        #[arg(long, default_value_t = 12345)]
        seed: u64,
    },
}

// =========================================================================
// Live Lockstep Bridge IPC Protocol (Canonical Server Engine -> Pure-Rust AI)
// =========================================================================

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum BridgeInMsg {
    #[serde(rename = "init")]
    Init {
        map_dir: String,
        variant: String,
        win_threshold_tenths: u32,
        #[allow(dead_code)]
        my_id: String,
        #[serde(default)]
        difficulty: Option<String>,
        #[serde(default)]
        disable_alliances: bool,
        #[serde(default)]
        max_ticks: Option<u32>,
    },
    #[serde(rename = "state")]
    State {
        tick: u32,
        in_spawn_phase: bool,
        spawn_phase_ticks: u32,
        #[serde(default)]
        start_tick: Option<u32>,
        my_id: String,
        /// Optional full owner RLE `[owner_small_id, run_len, ...]` (used on initial full sync / fallback)
        #[serde(default)]
        owner_rle: Vec<u32>,
        /// Fast incremental packed tile deltas `[tile_ref, state16, ...]` from `packedTileUpdates`!
        #[serde(default)]
        tile_deltas: Vec<u32>,
        #[serde(default)]
        full_sync: bool,
        #[serde(default)]
        force_spawn_pick: bool,
        players: Vec<LivePlayer>,
        structures: Vec<LiveStructure>,
        #[serde(default)]
        warships: Vec<LiveWarship>,
        #[serde(default)]
        boats: Vec<LiveBoat>,
        attacks: Vec<LiveAttack>,
        alliances: Vec<LiveAlliance>,
        incoming_requests: Vec<String>,
        #[serde(default)]
        outgoing_requests: Vec<String>,
        mirvs_launched: u32,
        #[serde(default)]
        nukes: Vec<LiveNuke>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LiveAlliance {
    Pair(String, String),
    Detailed {
        a: String,
        b: String,
        #[serde(default)]
        expires_at: Option<u32>,
    },
}

#[derive(Debug, Deserialize)]
struct LiveWarship {
    id: u32,
    owner_small_id: u16,
    tile: u32,
    #[serde(default)]
    patrol_tile: Option<u32>,
    #[serde(default)]
    health: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct LiveBoat {
    id: u32,
    owner_small_id: u16,
    #[serde(default)]
    target_small_id: u16,
    tile: u32,
    #[serde(default)]
    dst_tile: Option<u32>,
    troops: u64,
    #[serde(default)]
    retreating: bool,
}

#[derive(Debug, Deserialize)]
struct LiveNuke {
    owner_small_id: u16,
    unit_type: String,
    dst_tile: u32,
    current_tile: u32,
}

#[derive(Debug, Deserialize)]
struct LivePlayer {
    id: String,
    small_id: u16,
    name: String,
    player_type: String,
    alive: bool,
    has_spawned: bool,
    spawn_tile: Option<u32>,
    troops: f64,
    gold: u64,
    is_traitor: bool,
    #[serde(default)]
    traitor_ticks_left: Option<u32>,
    #[serde(default)]
    max_troops: Option<f64>,
    #[serde(default)]
    troop_regen: Option<f64>,
    #[serde(default)]
    is_spawn_immune: Option<bool>,
    #[serde(default)]
    total_gold_earned: Option<u64>,
    #[serde(default)]
    units_constructed: HashMap<String, u32>,
    #[serde(default)]
    friendly_small_ids: Vec<u16>,
    #[serde(default)]
    embargo_small_ids: Vec<u16>,
    #[serde(default)]
    relations: Vec<(u16, f64)>,
}

#[derive(Debug, Deserialize)]
struct LiveStructure {
    id: u32,
    owner_small_id: u16,
    unit_type: String,
    tile: u32,
    level: u16,
    under_construction: bool,
    in_cooldown: bool,
    #[serde(default)]
    cooldown_count: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct LiveAttack {
    #[serde(default)]
    id: Option<String>,
    attacker_small_id: u16,
    target_small_id: u16,
    troops: f64,
    retreating: bool,
}

#[derive(Debug, Serialize)]
struct BridgeOutMsg {
    tick: u32,
    intents: Vec<WireIntent>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
enum WireIntent {
    #[serde(rename = "spawn")]
    Spawn { tile: u32 },
    #[serde(rename = "attack")]
    Attack { target_id: Option<String>, troops: u64 },
    #[serde(rename = "boat")]
    Boat { dst: u32, troops: u64 },
    #[serde(rename = "build_unit")]
    BuildUnit { unit: String, tile: u32 },
    #[serde(rename = "upgrade_structure")]
    UpgradeStructure { unit: String, unit_id: u32 },
    #[serde(rename = "cancel_attack")]
    CancelAttack {
        target_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        attack_id: Option<String>,
    },
    #[serde(rename = "allianceRequest")]
    AllianceRequest { recipient: String },
    #[serde(rename = "breakAlliance")]
    BreakAlliance { recipient: String },
}

fn parse_unit_type_str(s: &str) -> Option<UnitType> {
    match s {
        "City" => Some(UnitType::City),
        "Port" => Some(UnitType::Port),
        "Factory" => Some(UnitType::Factory),
        "Defense Post" => Some(UnitType::DefensePost),
        "Missile Silo" => Some(UnitType::MissileSilo),
        "SAM Launcher" => Some(UnitType::SAMLauncher),
        "Warship" => Some(UnitType::Warship),
        "Atom Bomb" => Some(UnitType::AtomBomb),
        "Hydrogen Bomb" => Some(UnitType::HydrogenBomb),
        "MIRV" => Some(UnitType::MIRV),
        "MIRV Warhead" => Some(UnitType::MIRVWarhead),
        _ => None,
    }
}

fn unit_type_to_wire(ut: UnitType) -> &'static str {
    match ut {
        UnitType::City => "City",
        UnitType::Port => "Port",
        UnitType::Factory => "Factory",
        UnitType::DefensePost => "Defense Post",
        UnitType::MissileSilo => "Missile Silo",
        UnitType::SAMLauncher => "SAM Launcher",
        UnitType::Warship => "Warship",
        UnitType::AtomBomb => "Atom Bomb",
        UnitType::HydrogenBomb => "Hydrogen Bomb",
        UnitType::MIRV => "MIRV",
        _ => "City",
    }
}

fn parse_difficulty_str(s: Option<&str>) -> Difficulty {
    match s.unwrap_or("Hard").to_ascii_lowercase().as_str() {
        "easy" => Difficulty::Easy,
        "medium" => Difficulty::Medium,
        "impossible" => Difficulty::Impossible,
        _ => Difficulty::Hard,
    }
}

fn run_ipc_brain(
    start_weights: Option<PathBuf>,
    strategy_weights: Option<PathBuf>,
    ruleset_str: &str,
    sampling: SamplingConfig,
    seed: u64,
) -> Result<()> {
    let agent = FrontAiAgent::load(start_weights.as_deref(), strategy_weights.as_deref())?;
    let mut rng = if seed != 0 {
        ChaCha8Rng::seed_from_u64(seed)
    } else {
        ChaCha8Rng::from_entropy()
    };
    let ruleset = if ruleset_str.eq_ignore_ascii_case("openfront") {
        Ruleset::OpenFront
    } else {
        Ruleset::FrontWars
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = io::BufWriter::new(stdout.lock());

    let mut persistent_sim: Option<GameSim> = None;
    let mut small_to_sim: HashMap<u16, PlayerId> = HashMap::new();
    let mut sim_to_str: HashMap<PlayerId, String> = HashMap::new();
    let mut str_to_sim: HashMap<String, PlayerId> = HashMap::new();
    let mut prev_gold_by_id: HashMap<String, u64> = HashMap::new();
    let mut earned_gold_by_id: HashMap<String, u64> = HashMap::new();
    let mut alliance_req_cooldowns: HashMap<String, u32> = HashMap::new();
    let mut agent_state = AgentRuntimeState::default();
    let mut was_in_spawn_phase = true;
    let mut live_start_tick: u32 = 0;

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let msg: BridgeInMsg = serde_json::from_str(&line)
            .with_context(|| format!("Failed to parse bridge message: {}", &line[..line.len().min(200)]))?;

        match msg {
            BridgeInMsg::Init {
                map_dir,
                variant,
                win_threshold_tenths,
                difficulty,
                disable_alliances,
                max_ticks,
                ..
            } => {
                // CRITICAL: Use NATIVE 1:1 map physics (`linear_scale = 1.0, area_scale = 1.0`) matching live @openfront/engine!
                let map = Arc::new(GameMap::load_from_dir_native(Path::new(&map_dir), &variant)?);
                let mut cfg = match ruleset {
                    Ruleset::FrontWars => SimConfig::frontwars_default(1),
                    Ruleset::OpenFront => SimConfig::openfront_default(1),
                };
                cfg.win_threshold_tenths = win_threshold_tenths;
                cfg.difficulty = parse_difficulty_str(difficulty.as_deref());
                cfg.disable_alliances = disable_alliances;
                cfg.max_ticks = max_ticks.unwrap_or(6500);
                persistent_sim = Some(GameSim::new(map, cfg));
                small_to_sim.clear();
                sim_to_str.clear();
                str_to_sim.clear();
                prev_gold_by_id.clear();
                earned_gold_by_id.clear();
                alliance_req_cooldowns.clear();
                agent_state.reset();
                was_in_spawn_phase = true;
                live_start_tick = 0;

                let ack = BridgeOutMsg {
                    tick: 0,
                    intents: Vec::new(),
                };
                serde_json::to_writer(&mut out_lock, &ack)?;
                writeln!(&mut out_lock)?;
                out_lock.flush()?;
            }
            BridgeInMsg::State {
                tick,
                in_spawn_phase,
                spawn_phase_ticks,
                start_tick,
                my_id,
                owner_rle,
                tile_deltas,
                full_sync,
                force_spawn_pick,
                players,
                structures,
                warships,
                boats,
                attacks,
                alliances,
                incoming_requests,
                outgoing_requests,
                mirvs_launched,
                nukes,
            } => {
                let Some(ref mut sim) = persistent_sim else {
                    continue;
                };

                if was_in_spawn_phase && !in_spawn_phase {
                    live_start_tick = start_tick.unwrap_or(tick);
                    was_in_spawn_phase = false;
                } else if let Some(st) = start_tick {
                    live_start_tick = st;
                }
                sim.tick = tick;
                sim.start_tick = live_start_tick;
                sim.spawn_phase_active = in_spawn_phase;
                sim.config.spawn_phase_ticks = spawn_phase_ticks;
                sim.mirvs_launched = mirvs_launched;

                // Ensure every canonical player exists in persistent GameSim & update dynamic fields in-place!
                let mut my_sim_id: Option<PlayerId> = None;
                for lp in &players {
                    let pt = match lp.player_type.as_str() {
                        "BOT" => PlayerType::Bot,
                        "FAKEHUMAN" | "NATION" => PlayerType::Nation,
                        _ => PlayerType::Human,
                    };
                    let sid = if let Some(&existing) = str_to_sim.get(&lp.id) {
                        small_to_sim.insert(lp.small_id, existing);
                        existing
                    } else {
                        let new_sid = sim.add_player(lp.name.clone(), pt, PlayerBuffs::default());
                        small_to_sim.insert(lp.small_id, new_sid);
                        sim_to_str.insert(new_sid, lp.id.clone());
                        str_to_sim.insert(lp.id.clone(), new_sid);
                        new_sid
                    };

                    // Track cumulative gold earned accurately from canonical positive gold deltas when not explicitly sent
                    let prev_g = prev_gold_by_id.insert(lp.id.clone(), lp.gold).unwrap_or(lp.gold);
                    let earned_entry = earned_gold_by_id.entry(lp.id.clone()).or_insert(0);
                    if let Some(tge) = lp.total_gold_earned {
                        *earned_entry = tge;
                    } else if lp.gold > prev_g {
                        *earned_entry = earned_entry.saturating_add(lp.gold - prev_g);
                    }

                    let p = &mut sim.players[sid as usize];
                    p.player_type = pt;
                    p.alive = lp.alive;
                    p.has_spawned = lp.has_spawned;
                    p.spawn_tile = lp.spawn_tile;
                    p.troops = lp.troops;
                    p.gold = lp.gold;
                    p.total_gold_earned = *earned_entry;
                    p.live_max_troops = lp.max_troops;
                    p.live_troop_regen = lp.troop_regen;
                    p.live_spawn_immune = lp.is_spawn_immune;
                    if lp.is_traitor {
                        let left = lp.traitor_ticks_left.unwrap_or(100).max(1);
                        p.traitor_until = tick.saturating_add(left);
                    } else {
                        p.traitor_until = 0;
                    }
                    p.units_owned.clear();
                    p.units_constructed.clear();
                    for (ut_str, &cnt) in &lp.units_constructed {
                        if let Some(ut) = parse_unit_type_str(ut_str) {
                            p.units_constructed.insert(ut, cnt);
                        }
                    }
                    p.live_friendly_ids.clear();
                    p.embargoes.clear();
                    p.relations.clear();

                    if lp.id == my_id {
                        my_sim_id = Some(sid);
                    }
                }

                // Resolve small_id-referenced per-player relationships (friendlies, embargoes, relations)
                for lp in &players {
                    let Some(&sid) = str_to_sim.get(&lp.id) else {
                        continue;
                    };
                    let mut friendlies = HashSet::new();
                    for &f_small in &lp.friendly_small_ids {
                        if let Some(&f_sid) = small_to_sim.get(&f_small) {
                            if f_sid != sid {
                                friendlies.insert(f_sid);
                            }
                        }
                    }
                    let mut embs = HashMap::new();
                    for &e_small in &lp.embargo_small_ids {
                        if let Some(&e_sid) = small_to_sim.get(&e_small) {
                            embs.insert(e_sid, None);
                        }
                    }
                    let mut rels = HashMap::new();
                    for &(r_small, val) in &lp.relations {
                        if let Some(&r_sid) = small_to_sim.get(&r_small) {
                            rels.insert(r_sid, val);
                        }
                    }
                    let p = &mut sim.players[sid as usize];
                    p.live_friendly_ids = friendlies;
                    p.embargoes = embs;
                    p.relations = rels;
                }

                // Apply tile updates: FAST O(changed_tiles) incremental delta path, OR full RLE resync on tick 0/fallback!
                let total_tiles = sim.tile_state.len();
                if full_sync || !owner_rle.is_empty() {
                    // Full resync of tile_state & player geometry
                    sim.tile_state.fill(0);
                    sim.num_fallout_tiles = 0;
                    for p in sim.players.iter_mut().skip(1) {
                        p.num_tiles_owned = 0;
                        p.sum_x = 0;
                        p.sum_y = 0;
                        p.min_x = u32::MAX;
                        p.max_x = 0;
                        p.min_y = u32::MAX;
                        p.max_y = 0;
                        p.border_tiles.clear();
                        p.border_index.clear();
                    }
                    let mut tile_idx = 0usize;
                    let mut rle_i = 0usize;
                    while rle_i + 1 < owner_rle.len() && tile_idx < total_tiles {
                        let raw_owner = (owner_rle[rle_i] & 0x0FFF) as u16;
                        let has_fallout = (owner_rle[rle_i] & 0x2000) != 0;
                        let run = owner_rle[rle_i + 1] as usize;
                        rle_i += 2;
                        let mapped = if raw_owner == 0 {
                            0
                        } else {
                            *small_to_sim.get(&raw_owner).unwrap_or(&0)
                        };
                        let end = (tile_idx + run).min(total_tiles);
                        if mapped != 0 || has_fallout {
                            for t in tile_idx..end {
                                let mut st = mapped;
                                if has_fallout {
                                    st |= front_sim::sim::FALLOUT_BIT;
                                    sim.num_fallout_tiles += 1;
                                }
                                sim.tile_state[t] = st;
                                if mapped != 0 {
                                    let (tx, ty) = sim.map.coords(t as u32);
                                    let p = &mut sim.players[mapped as usize];
                                    p.num_tiles_owned += 1;
                                    p.sum_x += tx as u64;
                                    p.sum_y += ty as u64;
                                    p.min_x = p.min_x.min(tx);
                                    p.max_x = p.max_x.max(tx);
                                    p.min_y = p.min_y.min(ty);
                                    p.max_y = p.max_y.max(ty);
                                }
                            }
                        }
                        tile_idx = end;
                    }
                    let w = sim.map.width as usize;
                    let h = sim.map.height as usize;
                    for y in 0..h {
                        for x in 0..w {
                            let t = y * w + x;
                            let ow = sim.tile_state[t] & 0x0FFF;
                            if ow == 0 {
                                continue;
                            }
                            let mut is_b = false;
                            if x > 0 && sim.map.is_land((t - 1) as u32) && (sim.tile_state[t - 1] & 0x0FFF) != ow {
                                is_b = true;
                            } else if x + 1 < w && sim.map.is_land((t + 1) as u32) && (sim.tile_state[t + 1] & 0x0FFF) != ow {
                                is_b = true;
                            } else if y > 0 && sim.map.is_land((t - w) as u32) && (sim.tile_state[t - w] & 0x0FFF) != ow {
                                is_b = true;
                            } else if y + 1 < h && sim.map.is_land((t + w) as u32) && (sim.tile_state[t + w] & 0x0FFF) != ow {
                                is_b = true;
                            }
                            if is_b {
                                sim.players[ow as usize].add_border_tile(t as u32);
                            }
                        }
                    }
                } else if !tile_deltas.is_empty() {
                    let mut i = 0usize;
                    while i + 1 < tile_deltas.len() {
                        let t = tile_deltas[i];
                        let st16 = tile_deltas[i + 1];
                        i += 2;
                        if (t as usize) >= total_tiles {
                            continue;
                        }
                        let raw_owner = (st16 & 0x0FFF) as u16;
                        let has_fallout = (st16 & 0x2000) != 0;
                        let mapped = if raw_owner == 0 {
                            0
                        } else {
                            *small_to_sim.get(&raw_owner).unwrap_or(&0)
                        };
                        sim.apply_live_tile_delta(t, mapped, has_fallout);
                    }
                }

                // Repopulate dynamic unit/attack/diplomacy arrays cleanly from canonical snapshot
                sim.structures.clear();
                sim.warships.clear();
                sim.boats.clear();
                sim.attacks.clear();
                sim.nukes.clear();
                sim.alliances.clear();
                sim.alliance_requests.clear();

                let mut struct_id_to_type: HashMap<u32, UnitType> = HashMap::new();
                for ls in &structures {
                    let Some(&owner_sid) = small_to_sim.get(&ls.owner_small_id) else {
                        continue;
                    };
                    let Some(ut) = parse_unit_type_str(&ls.unit_type) else {
                        continue;
                    };
                    struct_id_to_type.insert(ls.id, ut);
                    *sim.players[owner_sid as usize].units_owned.entry(ut).or_insert(0) += ls.level as u32;
                    // Fallback if canonical units_constructed wasn't supplied for this unit type
                    sim.players[owner_sid as usize]
                        .units_constructed
                        .entry(ut)
                        .or_insert(0);
                    let cd_cnt = ls
                        .cooldown_count
                        .unwrap_or(if ls.in_cooldown { ls.level as usize } else { 0 });
                    sim.structures.push(front_sim::StructureUnit {
                        id: ls.id,
                        owner: owner_sid,
                        unit_type: ut,
                        tile: ls.tile,
                        level: ls.level,
                        construction_ticks_left: if ls.under_construction { 20 } else { 0 },
                        cooldown_queue: vec![tick; cd_cnt],
                        trade_rejections: 0,
                        last_train_tick: 0,
                        upgrade_start_tick: None,
                        upgrade_start_range: 70.0,
                        alive: true,
                    });
                }
                // If caller didn't send explicit `units_constructed`, mirror `units_owned` safely
                for lp in &players {
                    if lp.units_constructed.is_empty() {
                        if let Some(&sid) = str_to_sim.get(&lp.id) {
                            let owned_clone = sim.players[sid as usize].units_owned.clone();
                            sim.players[sid as usize].units_constructed = owned_clone;
                        }
                    }
                }

                // Populate active Warships so `owned_count(Warship)` is 100% exact!
                for lw in &warships {
                    let Some(&owner_sid) = small_to_sim.get(&lw.owner_small_id) else {
                        continue;
                    };
                    *sim.players[owner_sid as usize]
                        .units_owned
                        .entry(UnitType::Warship)
                        .or_insert(0) += 1;
                    sim.warships.push(WarshipUnit {
                        id: lw.id,
                        owner: owner_sid,
                        tile: lw.tile,
                        patrol_tile: lw.patrol_tile.unwrap_or(lw.tile),
                        health: lw.health.unwrap_or(1000),
                        max_health: 1000,
                        veterancy: 0,
                        vet_points: 0,
                        last_fire_tick: 0,
                        retreating_to_port: None,
                        manual_override_until: 0,
                        alive: true,
                    });
                }

                // Populate active TransportShips so `active_boats` is 100% exact (eliminates boat spam!)
                for lb in &boats {
                    let Some(&owner_sid) = small_to_sim.get(&lb.owner_small_id) else {
                        continue;
                    };
                    let tgt = if lb.target_small_id == 0 {
                        0
                    } else {
                        *small_to_sim.get(&lb.target_small_id).unwrap_or(&0)
                    };
                    sim.boats.push(TransportBoat {
                        id: lb.id,
                        owner: owner_sid,
                        target: tgt,
                        src_tile: lb.tile,
                        dst_tile: lb.dst_tile.unwrap_or(lb.tile),
                        current_tile: lb.tile,
                        troops: lb.troops,
                        ticks_remaining: 15,
                        total_ticks: 30,
                        retreating: lb.retreating,
                        alive: true,
                    });
                }

                // Populate active attacks (keeping canonical wire attack_id for exact CancelAttack!)
                let mut attack_id_by_target: HashMap<PlayerId, String> = HashMap::new();
                for (idx, la) in attacks.iter().enumerate() {
                    let Some(&att) = small_to_sim.get(&la.attacker_small_id) else {
                        continue;
                    };
                    let tgt = if la.target_small_id == 0 {
                        0
                    } else {
                        *small_to_sim.get(&la.target_small_id).unwrap_or(&0)
                    };
                    if Some(att) == my_sim_id && !la.retreating {
                        if let Some(ref aid_str) = la.id {
                            attack_id_by_target.entry(tgt).or_insert_with(|| aid_str.clone());
                        }
                    }
                    sim.attacks.push(front_sim::ActiveAttack {
                        id: idx as u32 + 1,
                        attacker: att,
                        target: tgt,
                        troops: la.troops,
                        tick_credit: 0.0,
                        is_boat_landing: false,
                        retreating: la.retreating,
                        retreat_execute_tick: None,
                        active: true,
                        heap: std::collections::BinaryHeap::new(),
                        border_set: std::collections::HashSet::new(),
                    });
                }

                // Populate in-flight nukes
                for (idx, ln) in nukes.iter().enumerate() {
                    let Some(&owner_sid) = small_to_sim.get(&ln.owner_small_id) else {
                        continue;
                    };
                    let Some(ut) = parse_unit_type_str(&ln.unit_type) else {
                        continue;
                    };
                    let dst = ln.dst_tile.min((total_tiles.saturating_sub(1)) as u32);
                    let cur = ln.current_tile.min((total_tiles.saturating_sub(1)) as u32);
                    let target_player = sim.tile_state[dst as usize] & 0x0FFF;
                    sim.nukes.push(front_sim::InFlightNuke {
                        id: idx as u32 + 1,
                        owner: owner_sid,
                        unit_type: ut,
                        src_tile: cur,
                        dst_tile: dst,
                        target_player,
                        current_tile: cur,
                        speed: 4.0,
                        total_ticks: 20,
                        elapsed_ticks: 0,
                        wait_ticks: 0,
                        targeted_by_sam: false,
                        alive: true,
                    });
                }

                // Populate alliances & requests
                for al in &alliances {
                    let (a_str, b_str, exp) = match al {
                        LiveAlliance::Pair(a, b) => (a.as_str(), b.as_str(), tick + 1000),
                        LiveAlliance::Detailed { a, b, expires_at } => {
                            (a.as_str(), b.as_str(), expires_at.unwrap_or(tick + 1000))
                        }
                    };
                    if let (Some(&a), Some(&b)) = (str_to_sim.get(a_str), str_to_sim.get(b_str)) {
                        sim.alliances.push(front_sim::Alliance {
                            a,
                            b,
                            created_at: 0,
                            expires_at: exp,
                        });
                    }
                }
                let mut my_outgoing_req_sids: HashSet<PlayerId> = HashSet::new();
                if let Some(pid) = my_sim_id {
                    for req_str in &incoming_requests {
                        if let Some(&from) = str_to_sim.get(req_str) {
                            sim.alliance_requests.push(front_sim::AllianceRequest {
                                from,
                                to: pid,
                                created_at: tick,
                                expires_at: tick + 200,
                            });
                        }
                    }
                    for req_str in &outgoing_requests {
                        if let Some(&to) = str_to_sim.get(req_str) {
                            my_outgoing_req_sids.insert(to);
                            sim.alliance_requests.push(front_sim::AllianceRequest {
                                from: pid,
                                to,
                                created_at: tick,
                                expires_at: tick + 200,
                            });
                            sim.players[pid as usize].last_alliance_req_tick.insert(to, tick);
                        }
                    }
                    for (recip_str, &sent_tick) in &alliance_req_cooldowns {
                        if let Some(&recip_sid) = str_to_sim.get(recip_str) {
                            sim.players[pid as usize]
                                .last_alliance_req_tick
                                .insert(recip_sid, sent_tick);
                        }
                    }
                }

                // Decide intents using StartLocationNet (spawn) or StrategyNet + Tactical Engine!
                let mut intents = Vec::new();
                if in_spawn_phase {
                    let my_spawned = my_sim_id.map_or(false, |pid| sim.players[pid as usize].has_spawned);
                    if !my_spawned || force_spawn_pick {
                        let existing: Vec<u32> = players
                            .iter()
                            .filter(|lp| lp.id != my_id && lp.has_spawned)
                            .filter_map(|lp| lp.spawn_tile)
                            .collect();
                        let rem = if spawn_phase_ticks > 0 {
                            (spawn_phase_ticks.saturating_sub(tick) as f32) / (spawn_phase_ticks as f32)
                        } else {
                            0.0
                        };
                        let feats = if let Some(pid) = my_sim_id {
                            extract_start_features_from_sim(sim, pid)
                        } else {
                            front_ai_core::extract_start_features(&sim.map, &existing, &sim.tile_state, rem, None)
                        };
                        let tile_opt = if let Some(ref net) = agent.start_net {
                            net.pick_best_tile(&feats)
                        } else {
                            let sc = front_ai_core::heuristic_score_candidates(&feats);
                            sc.iter()
                                .enumerate()
                                .filter(|&(i, _)| feats.candidate_valid[i])
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(i, _)| feats.candidate_tiles[i])
                        };
                        if let Some(tile) = tile_opt {
                            intents.push(WireIntent::Spawn { tile });
                        }
                    }
                } else if let Some(pid) = my_sim_id {
                    if sim.players[pid as usize].alive {
                        let (obs, mut dec) = if sampling.is_greedy() {
                            agent.decide_with_state(sim, pid, &mut agent_state)
                        } else {
                            agent.decide_with_sampling(sim, pid, &mut agent_state, sampling, &mut rng)
                        };

                        // Live anti-self-imprisonment & alliance-cap discipline:
                        // 1) Never allow concurrent active+outgoing alliances to box us in (cap at 1 in crowded Nation lobbies, 2 in small FFA).
                        // 2) If completely boxed behind allies (no TN border, no non-allied land border, troops >= 55% cap)
                        //    and policy didn't pick BreakAlliance, cleanly break alliance with the weakest bordering ally!
                        let alive_non_bots = sim
                            .players
                            .iter()
                            .skip(1)
                            .filter(|q| q.alive && q.player_type != PlayerType::Bot)
                            .count();
                        let active_allies = sim.alliances.iter().filter(|a| a.a == pid || a.b == pid).count();
                        let max_live_allies = if alive_non_bots > 10 {
                            1
                        } else if alive_non_bots >= 5 {
                            2
                        } else if alive_non_bots >= 3 {
                            1
                        } else {
                            0
                        };
                        let nbrs = sim.border_neighbors(pid);
                        let has_hostile_land_border = nbrs
                            .keys()
                            .any(|&nid| nid != 0 && !sim.is_allied(pid, nid));
                        let has_tn_border = nbrs.contains_key(&0);

                        // Suppress redundant/excess alliance proposals if at cap or would ally away our only neighbor
                        if dec.special_action >= 1 + front_ai_core::MAX_ENTITIES * 3
                            && dec.special_action < 1 + front_ai_core::MAX_ENTITIES * 4
                        {
                            let slot = dec.special_action - (1 + front_ai_core::MAX_ENTITIES * 3);
                            let target_ok = if obs.entity_valid[slot] {
                                let eid = obs.entity_ids[slot];
                                let other_hostile = nbrs
                                    .keys()
                                    .any(|&nid| nid != 0 && nid != eid && !sim.is_allied(pid, nid));
                                (active_allies + my_outgoing_req_sids.len()) < max_live_allies
                                    && (has_tn_border || other_hostile)
                            } else {
                                false
                            };
                            if !target_ok {
                                dec.special_action = 0;
                            }
                        }

                        // Anti-stall breakout if completely trapped behind allies with high troops
                        let max_t = sim.max_troops(pid).max(1.0);
                        let troop_ratio = sim.players[pid as usize].troops / max_t;
                        if dec.special_action == 0
                            && active_allies > 0
                            && !has_tn_border
                            && !has_hostile_land_border
                            && troop_ratio > 0.55
                        {
                            // Break alliance with the weakest bordering ally so next tick we can smash through!
                            let mut best_break: Option<(f64, usize)> = None;
                            for slot in 0..front_ai_core::MAX_ENTITIES {
                                let b_act = 1 + front_ai_core::MAX_ENTITIES * 4 + slot;
                                if obs.entity_valid[slot] && obs.special_mask[b_act] {
                                    let eid = obs.entity_ids[slot];
                                    if nbrs.contains_key(&eid) {
                                        let t = sim.players[eid as usize].troops;
                                        if best_break.map_or(true, |(bt, _)| t < bt) {
                                            best_break = Some((t, b_act));
                                        }
                                    }
                                }
                            }
                            if let Some((_, b_act)) = best_break {
                                dec.special_action = b_act;
                            }
                        }

                        let acts = execute_strategy_decision_with_state(sim, pid, &obs, dec, &mut agent_state);
                        for act in acts {
                            match act {
                                GameAction::Attack { target, troops } => {
                                    let tid = if target == 0 {
                                        None
                                    } else {
                                        sim_to_str.get(&target).cloned()
                                    };
                                    intents.push(WireIntent::Attack { target_id: tid, troops });
                                }
                                GameAction::BoatAttack { dst_tile, troops } => {
                                    intents.push(WireIntent::Boat { dst: dst_tile, troops });
                                }
                                GameAction::BuildUnit { unit_type, tile } => {
                                    intents.push(WireIntent::BuildUnit {
                                        unit: unit_type_to_wire(unit_type).to_string(),
                                        tile,
                                    });
                                }
                                GameAction::UpgradeStructure { unit_id } => {
                                    if let Some(&ut) = struct_id_to_type.get(&unit_id) {
                                        intents.push(WireIntent::UpgradeStructure {
                                            unit: unit_type_to_wire(ut).to_string(),
                                            unit_id,
                                        });
                                    }
                                }
                                GameAction::CancelAttack { target } => {
                                    if let Some(tid) = sim_to_str.get(&target) {
                                        intents.push(WireIntent::CancelAttack {
                                            target_id: tid.clone(),
                                            attack_id: attack_id_by_target.get(&target).cloned(),
                                        });
                                    }
                                }
                                GameAction::AllianceRequest { target } => {
                                    if let Some(tid) = sim_to_str.get(&target) {
                                        alliance_req_cooldowns.insert(tid.clone(), tick);
                                        intents.push(WireIntent::AllianceRequest {
                                            recipient: tid.clone(),
                                        });
                                    }
                                }
                                GameAction::BreakAlliance { target } => {
                                    if let Some(tid) = sim_to_str.get(&target) {
                                        intents.push(WireIntent::BreakAlliance {
                                            recipient: tid.clone(),
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }

                let resp = BridgeOutMsg { tick, intents };
                serde_json::to_writer(&mut out_lock, &resp)?;
                writeln!(&mut out_lock)?;
                out_lock.flush()?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_benchmark(
    map_dirs: Vec<PathBuf>,
    variant: String,
    max_dim: Option<u32>,
    ruleset_str: String,
    opponent_tier: u8,
    opponent_buff: f64,
    num_humans: usize,
    num_bots: usize,
    games: usize,
    max_ticks: u32,
    start_weights: Option<PathBuf>,
    strategy_weights: Option<PathBuf>,
    seed: u64,
) -> Result<()> {
    let ruleset = if ruleset_str.eq_ignore_ascii_case("openfront") {
        Ruleset::OpenFront
    } else {
        Ruleset::FrontWars
    };
    let mut map_pool: Vec<Arc<GameMap>> = Vec::new();
    for d in &map_dirs {
        map_pool.push(Arc::new(GameMap::load_from_dir(d, &variant, max_dim)?));
    }
    if map_pool.is_empty() {
        map_pool.push(Arc::new(GameMap::generate_procedural(160, 104, seed)));
    }
    let agent = FrontAiAgent::load(start_weights.as_deref(), strategy_weights.as_deref())?;

    let t0 = std::time::Instant::now();
    let results: Vec<(bool, u16, u32)> = (0..games)
        .into_par_iter()
        .map(|gi| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add((gi as u64 + 1) * 31337));
            let map = map_pool[gi % map_pool.len()].clone();
            let mut cfg = match ruleset {
                Ruleset::FrontWars => SimConfig::frontwars_default(rng.gen()),
                Ruleset::OpenFront => SimConfig::openfront_default(rng.gen()),
            };
            cfg.fast_spawn_phase = true;
            cfg.max_ticks = max_ticks;
            let mut sim = GameSim::new(map, cfg);
            let aid = sim.add_player("FrontAI", PlayerType::Human, PlayerBuffs::default());
            let experts = OpponentStyle::expert_archetypes();
            let mut bots = Vec::new();
            for i in 0..num_humans.saturating_sub(1) {
                let mut buffs = PlayerBuffs::default();
                if opponent_tier >= 3 && opponent_buff > 1.0 {
                    buffs.troop_growth_mult = opponent_buff;
                    buffs.gold_mult = opponent_buff;
                    buffs.max_troops_mult = 1.0 + (opponent_buff - 1.0) * 0.5;
                }
                let pid = sim.add_player(format!("Opp_{}", i), PlayerType::Human, buffs);
                let style = match opponent_tier {
                    0 => OpponentStyle::Nation,
                    1 => OpponentStyle::GoodHuman,
                    _ => experts[rng.gen_range(0..experts.len())],
                };
                bots.push(ScriptedBot::new(pid, style, &mut rng));
            }
            for i in 0..num_bots {
                let pid = sim.add_player(format!("Bot_{}", i), PlayerType::Bot, PlayerBuffs::default());
                bots.push(ScriptedBot::new(pid, OpponentStyle::Bot, &mut rng));
            }
            let mut a_state = AgentRuntimeState::default();
            let spawn_rank = rng.gen_range(0..num_humans.max(1));
            for (idx, b) in bots.iter_mut().enumerate() {
                if idx == spawn_rank {
                    agent.step_with_state(&mut sim, aid, &mut a_state);
                }
                b.act(&mut sim);
            }
            if !sim.players[aid as usize].has_spawned {
                agent.step_with_state(&mut sim, aid, &mut a_state);
            }
            sim.end_spawn_phase();

            while !sim.done {
                agent.step_with_state(&mut sim, aid, &mut a_state);
                for b in &mut bots {
                    b.act(&mut sim);
                }
                sim.step_tick();
            }
            let won = sim.winner == Some(aid);
            let place = sim.players[aid as usize].finish_place.unwrap_or(num_humans as u16);
            (won, place, sim.tick)
        })
        .collect();

    let elapsed = t0.elapsed().as_secs_f64();
    let wins = results.iter().filter(|r| r.0).count();
    let n = results.len() as f64;
    let p_hat = wins as f64 / n;
    let z = 1.96;
    let denom = 1.0 + z * z / n;
    let center = (p_hat + z * z / (2.0 * n)) / denom;
    let margin = (z * ((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n).sqrt()) / denom;
    let avg_ticks = results.iter().map(|r| r.2 as f64).sum::<f64>() / n;
    let avg_place = results.iter().map(|r| r.1 as f64).sum::<f64>() / n;

    println!(
        "Benchmark: {}/{} wins ({:.1}%, 95% Wilson CI [{:.1}%, {:.1}%]) | avg_place={:.2} | avg_ticks={:.0} | {:.2}s ({:.1} games/s)",
        wins,
        games,
        p_hat * 100.0,
        (center - margin).max(0.0) * 100.0,
        (center + margin).min(1.0) * 100.0,
        avg_place,
        avg_ticks,
        elapsed,
        n / elapsed.max(1e-6)
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::IpcBrain {
            start_weights,
            strategy_weights,
            ruleset,
            greedy,
            mil_temp,
            ratio_temp,
            econ_temp,
            spc_temp,
            min_p,
            seed,
        } => {
            let env_f32 = |k: &str, def: f32| -> f32 {
                std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
            };
            let env_u64 = |k: &str, def: u64| -> u64 {
                std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(def)
            };
            let base = if greedy {
                SamplingConfig::greedy()
            } else {
                SamplingConfig::alphastar()
            };
            run_ipc_brain(
                start_weights,
                strategy_weights,
                &ruleset,
                SamplingConfig {
                    mil_temp: mil_temp.unwrap_or_else(|| env_f32("OSCAR_MIL_TEMP", base.mil_temp)),
                    ratio_temp: ratio_temp.unwrap_or_else(|| env_f32("OSCAR_RATIO_TEMP", base.ratio_temp)),
                    econ_temp: econ_temp.unwrap_or_else(|| env_f32("OSCAR_ECON_TEMP", base.econ_temp)),
                    spc_temp: spc_temp.unwrap_or_else(|| env_f32("OSCAR_SPC_TEMP", base.spc_temp)),
                    min_p: min_p.unwrap_or_else(|| env_f32("OSCAR_MIN_P", base.min_p)),
                },
                seed.unwrap_or_else(|| env_u64("OSCAR_SEED", 0)),
            )
        }
        Command::Benchmark {
            map_dirs,
            variant,
            max_dim,
            ruleset,
            opponent_tier,
            opponent_buff,
            num_humans,
            num_bots,
            games,
            max_ticks,
            start_weights,
            strategy_weights,
            seed,
        } => run_benchmark(
            map_dirs,
            variant,
            max_dim,
            ruleset,
            opponent_tier,
            opponent_buff,
            num_humans,
            num_bots,
            games,
            max_ticks,
            start_weights,
            strategy_weights,
            seed,
        ),
    }
}
