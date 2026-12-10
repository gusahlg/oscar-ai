use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use front_ai_core::{
    execute_strategy_decision_with_state, extract_start_features_from_sim, AgentRuntimeState,
    FrontAiAgent,
};
use front_sim::{
    GameAction, GameMap, GameSim, OpponentStyle, PlayerBuffs, PlayerId, PlayerType, Ruleset,
    ScriptedBot, SimConfig, UnitType,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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
    },
    #[serde(rename = "state")]
    State {
        tick: u32,
        in_spawn_phase: bool,
        spawn_phase_ticks: u32,
        my_id: String,
        /// Base64 or raw RLE owner array: `[owner_small_id, run_len, ...]`
        owner_rle: Vec<u32>,
        players: Vec<LivePlayer>,
        structures: Vec<LiveStructure>,
        attacks: Vec<LiveAttack>,
        alliances: Vec<(String, String)>,
        incoming_requests: Vec<String>,
        mirvs_launched: u32,
        #[serde(default)]
        nukes: Vec<LiveNuke>,
    },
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
}

#[derive(Debug, Deserialize)]
struct LiveAttack {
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
    CancelAttack { target_id: String },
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

fn run_ipc_brain(
    start_weights: Option<PathBuf>,
    strategy_weights: Option<PathBuf>,
    ruleset_str: &str,
) -> Result<()> {
    let agent = FrontAiAgent::load(start_weights.as_deref(), strategy_weights.as_deref())?;
    let ruleset = if ruleset_str.eq_ignore_ascii_case("openfront") {
        Ruleset::OpenFront
    } else {
        Ruleset::FrontWars
    };

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = io::BufWriter::new(stdout.lock());

    let mut cached_map: Option<Arc<GameMap>> = None;
    let mut win_thresh = 720u32;
    let mut last_spawn_sent = false;
    let mut alliance_req_cooldowns: HashMap<String, u32> = HashMap::new();
    let mut agent_state = AgentRuntimeState::default();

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
                ..
            } => {
                let m = GameMap::load_from_dir(Path::new(&map_dir), &variant, None)?;
                cached_map = Some(Arc::new(m));
                win_thresh = win_threshold_tenths;
                last_spawn_sent = false;
                agent_state.reset();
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
                my_id,
                owner_rle,
                players,
                structures,
                attacks,
                alliances,
                incoming_requests,
                mirvs_launched,
                nukes,
            } => {
                let Some(ref map) = cached_map else {
                    continue;
                };
                // Reconstruct compact shadow GameSim from canonical server state snapshot!
                let mut cfg = match ruleset {
                    Ruleset::FrontWars => SimConfig::frontwars_default(tick as u64),
                    Ruleset::OpenFront => SimConfig::openfront_default(tick as u64),
                };
                cfg.win_threshold_tenths = win_thresh;
                cfg.spawn_phase_ticks = spawn_phase_ticks;
                let mut sim = GameSim::new(map.clone(), cfg);
                sim.tick = tick;
                sim.spawn_phase_active = in_spawn_phase;
                sim.mirvs_launched = mirvs_launched;

                let mut small_to_sim: HashMap<u16, PlayerId> = HashMap::new();
                let mut sim_to_str: HashMap<PlayerId, String> = HashMap::new();
                let mut str_to_sim: HashMap<String, PlayerId> = HashMap::new();
                let mut my_sim_id: Option<PlayerId> = None;

                for lp in &players {
                    let pt = match lp.player_type.as_str() {
                        "BOT" => PlayerType::Bot,
                        "FAKEHUMAN" | "NATION" => PlayerType::Nation,
                        _ => PlayerType::Human,
                    };
                    let sid = sim.add_player(lp.name.clone(), pt, PlayerBuffs::default());
                    let p = &mut sim.players[sid as usize];
                    p.alive = lp.alive;
                    p.has_spawned = lp.has_spawned;
                    p.spawn_tile = lp.spawn_tile;
                    p.troops = lp.troops;
                    p.gold = lp.gold;
                    if lp.is_traitor {
                        p.traitor_until = tick + 100;
                    }
                    small_to_sim.insert(lp.small_id, sid);
                    sim_to_str.insert(sid, lp.id.clone());
                    str_to_sim.insert(lp.id.clone(), sid);
                    if lp.id == my_id {
                        my_sim_id = Some(sid);
                    }
                }

                // Decode owner RLE directly into sim.tile_state & player counts/borders
                let mut tile_idx = 0usize;
                let total_tiles = sim.tile_state.len();
                let mut rle_i = 0usize;
                while rle_i + 1 < owner_rle.len() && tile_idx < total_tiles {
                    let raw_owner = owner_rle[rle_i] as u16;
                    let run = owner_rle[rle_i + 1] as usize;
                    rle_i += 2;
                    let mapped = if raw_owner == 0 {
                        0
                    } else {
                        *small_to_sim.get(&raw_owner).unwrap_or(&0)
                    };
                    let end = (tile_idx + run).min(total_tiles);
                    if mapped != 0 {
                        for t in tile_idx..end {
                            sim.tile_state[t] = mapped;
                            let (tx, ty) = map.coords(t as u32);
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
                    tile_idx = end;
                }

                // Rebuild border tiles cleanly for alive players (fast linear pass)
                let w = map.width as usize;
                let h = map.height as usize;
                for y in 0..h {
                    for x in 0..w {
                        let t = y * w + x;
                        let ow = sim.tile_state[t] & 0x0FFF;
                        if ow == 0 {
                            continue;
                        }
                        let mut is_b = false;
                        if x > 0 && map.is_land((t - 1) as u32) && (sim.tile_state[t - 1] & 0x0FFF) != ow {
                            is_b = true;
                        } else if x + 1 < w && map.is_land((t + 1) as u32) && (sim.tile_state[t + 1] & 0x0FFF) != ow {
                            is_b = true;
                        } else if y > 0 && map.is_land((t - w) as u32) && (sim.tile_state[t - w] & 0x0FFF) != ow {
                            is_b = true;
                        } else if y + 1 < h && map.is_land((t + w) as u32) && (sim.tile_state[t + w] & 0x0FFF) != ow {
                            is_b = true;
                        }
                        if is_b {
                            sim.players[ow as usize].add_border_tile(t as u32);
                        }
                    }
                }

                // Populate structures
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
                    *sim.players[owner_sid as usize].units_constructed.entry(ut).or_insert(0) += ls.level as u32;
                    sim.structures.push(front_sim::StructureUnit {
                        id: ls.id,
                        owner: owner_sid,
                        unit_type: ut,
                        tile: ls.tile,
                        level: ls.level,
                        construction_ticks_left: if ls.under_construction { 20 } else { 0 },
                        cooldown_queue: if ls.in_cooldown { vec![tick; ls.level as usize] } else { Vec::new() },
                        trade_rejections: 0,
                        last_train_tick: 0,
                        upgrade_start_tick: None,
                        upgrade_start_range: 70.0,
                        alive: true,
                    });
                }

                // Populate active attacks
                for (idx, la) in attacks.iter().enumerate() {
                    let Some(&att) = small_to_sim.get(&la.attacker_small_id) else {
                        continue;
                    };
                    let tgt = if la.target_small_id == 0 {
                        0
                    } else {
                        *small_to_sim.get(&la.target_small_id).unwrap_or(&0)
                    };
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

                // Populate in-flight nukes so StrategyNet v4 sees incoming nuclear threats live!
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
                for (a_str, b_str) in &alliances {
                    if let (Some(&a), Some(&b)) = (str_to_sim.get(a_str), str_to_sim.get(b_str)) {
                        sim.alliances.push(front_sim::Alliance {
                            a,
                            b,
                            created_at: 0,
                            expires_at: tick + 1000,
                        });
                    }
                }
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
                    // Restore persisted alliance request cooldowns so we never spam duplicate requests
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
                    // Pick optimal spawn tile using StartLocationNet (and re-evaluate once mid-spawn if someone crowds us!)
                    let should_pick = !last_spawn_sent || (tick > 20 && tick % 40 == 0);
                    if should_pick {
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
                            extract_start_features_from_sim(&sim, pid)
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
                            last_spawn_sent = true;
                            intents.push(WireIntent::Spawn { tile });
                        }
                    }
                } else if let Some(pid) = my_sim_id {
                    if sim.players[pid as usize].alive {
                        let (obs, dec) = agent.decide_with_state(&sim, pid, &mut agent_state);
                        let acts = execute_strategy_decision_with_state(&mut sim, pid, &obs, dec, &mut agent_state);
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
        } => run_ipc_brain(start_weights, strategy_weights, &ruleset),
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
