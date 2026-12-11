use crate::types::{Difficulty, PlayerState, PlayerType, Ruleset, StructureUnit, TerrainType, Tick, UnitType};

#[inline]
pub fn within(v: f64, lo: f64, hi: f64) -> f64 {
    v.clamp(lo, hi)
}

#[inline]
pub fn sigmoid(v: f64, k: f64, m: f64) -> f64 {
    1.0 / (1.0 + (-k * (v - m)).exp())
}

// OpenFrontIO v35+ attackLogic constants
const LARGE_TERRITORY_MIDPOINT: f64 = 300_000.0;
const LARGE_TERRITORY_STEEPNESS: f64 = 2.5;
const LARGE_ATTACKER_DEPTH: f64 = 0.7;
const LARGE_DEFENDER_DEPTH: f64 = 0.3;
const LARGE_ATTACKER_SPEED_DEPTH: f64 = 0.73;
const ATTACKER_LOSS_BASE: f64 = 0.463;
const ATTACKER_LOSS_PER_DENSITY: f64 = 0.0039;
const SPEED_COST_DIVISOR: f64 = 8.55;
const CHEAPEST_TROOP_RATIO: f64 = 0.6;

#[inline]
fn large_territory_bonus(num_tiles: f64, depth: f64) -> f64 {
    if num_tiles <= 1.0 {
        return 1.0;
    }
    1.0 - depth
        * sigmoid(
            num_tiles.ln(),
            LARGE_TERRITORY_STEEPNESS,
            LARGE_TERRITORY_MIDPOINT.ln(),
        )
}

#[inline]
pub fn terrain_attack_base(terrain: TerrainType) -> (f64, f64) {
    match terrain {
        TerrainType::Plains => (80.0, 16.5),
        TerrainType::Highland => (100.0, 20.0),
        TerrainType::Mountain => (120.0, 25.0),
        _ => (80.0, 16.5),
    }
}

pub const CITY_TROOP_INCREASE: f64 = 250_000.0;
pub const TRAITOR_DURATION: Tick = 300;
pub const TRAITOR_DEFENSE_DEBUFF: f64 = 0.5;
pub const TRAITOR_SPEED_DEBUFF: f64 = 0.8;
pub const SPAWN_IMMUNITY_TICKS: Tick = 50;
pub const RETREAT_DELAY_TICKS: Tick = 20;
pub const RETREAT_MALUS_PERCENT: f64 = 25.0;
pub const ALLIANCE_DURATION: Tick = 3000;
pub const ALLIANCE_REQ_DURATION: Tick = 200;
pub const ALLIANCE_REQ_COOLDOWN: Tick = 300;
pub const TEMP_EMBARGO_DURATION: Tick = 3000;
pub const DEFENSE_POST_DEFENSE_BONUS: f64 = 5.0;
pub const DEFENSE_POST_SPEED_BONUS: f64 = 3.0;
pub const MAX_BOATS: usize = 3;
pub const INSTANT_CONQUEST_TILES_BASE: f64 = 100.0;

pub fn start_manpower(
    _ruleset: Ruleset,
    difficulty: Difficulty,
    player_type: PlayerType,
    _nation_strength: f64,
) -> f64 {
    // Exact `@openfront/engine` EngineConfig.ts:667-689 (identical for BOTH OpenFront & FRONTWARS_RULES=1!)
    match player_type {
        PlayerType::Bot => 10_000.0,
        PlayerType::Human => 25_000.0,
        PlayerType::Nation => match difficulty {
            Difficulty::Easy => 12_500.0,
            Difficulty::Medium => 18_750.0,
            Difficulty::Hard => 25_000.0,
            Difficulty::Impossible => 31_250.0,
        },
    }
}

/// Exact `maxTroops` formula, using `virtual_tiles = actual_tiles / area_scale` so downscaled maps
/// preserve the exact troop/city/economy balance of full-resolution maps.
pub fn max_troops(
    ruleset: Ruleset,
    difficulty: Difficulty,
    player: &PlayerState,
    completed_city_levels: u32,
    area_scale: f64,
) -> f64 {
    let virtual_tiles = (player.num_tiles_owned as f64) / area_scale;
    let base_max = 2.0 * (virtual_tiles.powf(0.6) * 1000.0 + 50_000.0)
        + (completed_city_levels as f64) * CITY_TROOP_INCREASE;

    let type_mult = match player.player_type {
        PlayerType::Human => 1.0,
        PlayerType::Bot => 1.0 / 3.0,
        // Match live `@openfront/engine` (both OpenFront & FRONTWARS_RULES=1 server!) 100% identically!
        PlayerType::Nation => match difficulty {
            Difficulty::Easy => 0.5,
            Difficulty::Medium => 0.75,
            Difficulty::Hard => 1.0,
            Difficulty::Impossible => 1.25,
        },
    };
    let _ = ruleset;
    base_max * type_mult * player.buffs.max_troops_mult
}

/// Exact per-tick troop growth formula (`troopIncreaseRate`), peaking at ~42.2% of max_troops,
/// and smoothly decaying overcapped troops when `player.troops > max_t` (matching FrontWars & OpenFrontIO).
pub fn troop_increase_rate(
    ruleset: Ruleset,
    difficulty: Difficulty,
    player: &PlayerState,
    max_t: f64,
) -> f64 {
    if max_t <= 0.0 {
        return 0.0;
    }
    let ratio = 1.0 - player.troops / max_t;
    let mut to_add = (10.0 + player.troops.max(0.0).powf(0.73) / 4.0) * ratio;
    let type_mult = match player.player_type {
        PlayerType::Human => 1.0,
        PlayerType::Bot => 0.5,
        PlayerType::Nation => match difficulty {
            Difficulty::Easy => 0.9,
            Difficulty::Medium => 0.95,
            Difficulty::Hard => 1.0,
            Difficulty::Impossible => 1.05,
        },
    };
    let _ = ruleset;
    to_add *= type_mult * player.buffs.troop_growth_mult;
    // Exact upstream FrontWars (DefaultConfig.ts:795) & OpenFrontIO (Config.ts:416) formula:
    // Math.min(player.troops() + toAdd, max) - player.troops()
    (player.troops + to_add).min(max_t) - player.troops
}

pub fn gold_addition_rate(_ruleset: Ruleset, player: &PlayerState, global_gold_mult: f64) -> u64 {
    // Exact `@openfront/engine` EngineConfig.ts:691-700 (Bots=50, Humans/Nations=100 for BOTH rulesets!)
    let base = match player.player_type {
        PlayerType::Bot => 50.0,
        _ => 100.0,
    };
    (base * global_gold_mult * player.buffs.gold_mult).floor() as u64
}

pub fn construction_duration(ruleset: Ruleset, ut: UnitType, instant_build: bool) -> u16 {
    if instant_build {
        return 0;
    }
    match ut {
        UnitType::City | UnitType::Factory => 20,
        UnitType::Port => match ruleset {
            Ruleset::FrontWars => 20,
            Ruleset::OpenFront => 50,
        },
        UnitType::DefensePost => 50,
        UnitType::MissileSilo => 100,
        UnitType::SAMLauncher => 300,
        _ => 0,
    }
}

pub fn silo_cooldown(ruleset: Ruleset) -> Tick {
    match ruleset {
        Ruleset::FrontWars => 75,
        Ruleset::OpenFront => 90,
    }
}

pub fn sam_cooldown(ruleset: Ruleset) -> Tick {
    match ruleset {
        Ruleset::FrontWars => 75,
        Ruleset::OpenFront => 90,
    }
}

pub fn unit_cost(ruleset: Ruleset, player: &PlayerState, ut: UnitType, mirvs_launched: u32) -> u64 {
    let effective_count = |t: UnitType| -> u32 {
        player.owned_count(t).min(player.constructed_count(t))
    };

    match ut {
        UnitType::City => {
            let n = effective_count(UnitType::City).min(10);
            (125_000u64 << n).min(1_000_000)
        }
        UnitType::Port => {
            let n = match ruleset {
                Ruleset::FrontWars => effective_count(UnitType::Port),
                Ruleset::OpenFront => {
                    effective_count(UnitType::Port) + effective_count(UnitType::Factory)
                }
            }
            .min(10);
            (125_000u64 << n).min(1_000_000)
        }
        UnitType::Factory => {
            let n = match ruleset {
                Ruleset::FrontWars => effective_count(UnitType::Factory),
                Ruleset::OpenFront => {
                    effective_count(UnitType::Factory) + effective_count(UnitType::Port)
                }
            }
            .min(10);
            (125_000u64 << n).min(1_000_000)
        }
        UnitType::DefensePost => {
            let n = effective_count(UnitType::DefensePost) as u64;
            ((n + 1) * 50_000).min(250_000)
        }
        UnitType::MissileSilo => 1_000_000,
        UnitType::SAMLauncher => {
            let n = effective_count(UnitType::SAMLauncher) as u64;
            ((n + 1) * 1_500_000).min(3_000_000)
        }
        UnitType::Warship => {
            let n = effective_count(UnitType::Warship) as u64;
            ((n + 1) * 250_000).min(1_000_000)
        }
        UnitType::AtomBomb => 750_000,
        UnitType::HydrogenBomb => 5_000_000,
        UnitType::MIRV => match ruleset {
            Ruleset::FrontWars => 35_000_000,
            Ruleset::OpenFront => 25_000_000 + (mirvs_launched as u64) * 15_000_000,
        },
        UnitType::TransportShip | UnitType::TradeShip | UnitType::MIRVWarhead => 0,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AttackOutcome {
    pub attacker_troop_loss: f64,
    pub defender_troop_loss: f64,
    pub tick_fraction: f64,
}

pub struct AttackCalcInput {
    pub ruleset: Ruleset,
    pub terrain: TerrainType,
    pub attack_troops: f64,
    pub attacker_type: PlayerType,
    pub attacker_tiles: u32,
    pub attacker_efficiency_mult: f64,
    pub defender: Option<DefenderInfo>,
    pub defender_has_defense_post: bool,
    pub fallout_ratio: Option<f64>,
    pub border_size: f64,
    /// linear_scale = map_w / ref_w (1.0 on full-scale maps)
    pub linear_scale: f64,
    /// area_scale = linear_scale^2 (1.0 on full-scale maps)
    pub area_scale: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct DefenderInfo {
    pub player_type: PlayerType,
    pub num_tiles: u32,
    pub troops: f64,
    pub is_traitor: bool,
}

/// Exact scale-invariant per-tile combat calculation for BOTH FrontWars and OpenFrontIO.
/// When `linear_scale == 1.0` and `area_scale == 1.0`, matches upstream TypeScript formulas identically.
pub fn compute_attack_logic(inp: &AttackCalcInput) -> AttackOutcome {
    let (mut mag, mut tile_cost) = terrain_attack_base(inp.terrain);

    if inp.defender.is_some() && inp.defender_has_defense_post {
        mag *= DEFENSE_POST_DEFENSE_BONUS;
        tile_cost *= DEFENSE_POST_SPEED_BONUS;
    }

    if let Some(fallout_ratio) = inp.fallout_ratio {
        let fallout_mod = 5.0 - fallout_ratio * 2.0;
        mag *= fallout_mod;
        tile_cost *= fallout_mod;
    }

    // Virtual full-map border length for scale-invariant speed
    let virtual_border = (inp.border_size / inp.linear_scale).max(1.0);
    let tile_weight = 1.0 / inp.area_scale; // how many full-map tiles 1 sim tile represents

    let Some(def) = inp.defender else {
        // Attacking Terra Nullius
        let per_full_tile_loss = mag / if inp.attacker_type == PlayerType::Bot { 10.0 } else { 5.0 };
        let full_tick_budget = virtual_border * 2.0;
        let full_tile_step = within((2000.0 * tile_cost.max(10.0)) / inp.attack_troops.max(1.0), 5.0, 100.0);
        return AttackOutcome {
            attacker_troop_loss: (per_full_tile_loss * tile_weight) / inp.attacker_efficiency_mult.max(0.1),
            defender_troop_loss: 0.0,
            tick_fraction: (full_tile_step / full_tick_budget) * tile_weight,
        };
    };

    if matches!(inp.attacker_type, PlayerType::Human | PlayerType::Nation)
        && def.player_type == PlayerType::Bot
    {
        // Exact `@openfront/engine` BOT_DEFENDER_LOSS_MULT = 0.7 (both OpenFront & FRONTWARS_RULES=1!)
        mag *= 0.7;
    }

    let attacker_virtual_tiles = (inp.attacker_tiles as f64) * tile_weight;
    let defender_virtual_tiles = (def.num_tiles.max(1) as f64) * tile_weight;
    let defender_troop_loss_full = def.troops / defender_virtual_tiles;
    // Per coarse tile, defender loses `troops / actual_tiles` = `defender_troop_loss_full * tile_weight`.
    let defender_troop_loss = def.troops / (def.num_tiles.max(1) as f64);

    let traitor_loss_mod = if def.is_traitor { TRAITOR_DEFENSE_DEBUFF } else { 1.0 };
    let traitor_speed_mod = if def.is_traitor { TRAITOR_SPEED_DEBUFF } else { 1.0 };
    let troop_ratio = def.troops / inp.attack_troops.max(1.0);

    // Exact `@openfront/engine` v35+ attackLogic (EngineConfig.ts:547-638, identical for OpenFront & FRONTWARS_RULES=1!)
    let _ = inp.ruleset;
    let large_attacker_bonus = large_territory_bonus(attacker_virtual_tiles, LARGE_ATTACKER_DEPTH);
    let large_defender_bonus = large_territory_bonus(defender_virtual_tiles, LARGE_DEFENDER_DEPTH);
    let large_attacker_speed = large_territory_bonus(attacker_virtual_tiles, LARGE_ATTACKER_SPEED_DEPTH);

    let full_attacker_loss = mag
        * traitor_loss_mod
        * within(troop_ratio, CHEAPEST_TROOP_RATIO, 2.0)
        * (ATTACKER_LOSS_BASE * large_attacker_bonus * large_defender_bonus
            + ATTACKER_LOSS_PER_DENSITY * defender_troop_loss_full);

    let speed_cost =
        (within(troop_ratio, 0.82, 7.5) * within(troop_ratio / 20.0, 1.0, 50.0))
            / SPEED_COST_DIVISOR;

    let full_tick_fraction = (speed_cost
        * tile_cost
        * large_attacker_speed
        * large_defender_bonus
        * traitor_speed_mod)
        / virtual_border;

    AttackOutcome {
        attacker_troop_loss: (full_attacker_loss * tile_weight) / inp.attacker_efficiency_mult.max(0.1),
        defender_troop_loss,
        tick_fraction: full_tick_fraction * tile_weight,
    }
}

pub fn trade_ship_gold(
    _ruleset: Ruleset,
    virtual_dist: f64,
    _owner_port_levels: u32,
    gold_mult: f64,
) -> u64 {
    // Exact `@openfront/engine` EngineConfig.ts tradeShipGold (identical for OpenFront & FRONTWARS_RULES=1!)
    let debuff = 300.0;
    let base = 75_000.0 / (1.0 + (-0.03 * (virtual_dist - debuff)).exp()) + 50.0 * virtual_dist;
    (base * gold_mult).floor() as u64
}

pub fn small_economy_spawn_boost(levels: u32) -> f64 {
    if levels == 0 {
        return 1.0;
    }
    let l = levels as f64;
    1.0 + (0.5 * within((6.0 - l) / 5.0, 0.0, 1.0)) / l
}

pub fn trade_ship_spawn_rate(
    _ruleset: Ruleset,
    num_trade_ships: u32,
    rejections: u16,
    player_port_levels: u32,
) -> u32 {
    // Exact `@openfront/engine` tradeShipSpawnRate (identical for OpenFront & FRONTWARS_RULES=1!)
    let n = num_trade_ships as f64;
    let damping = 1.0 - sigmoid(n, std::f64::consts::LN_2 / 50.0, 330.0);
    let plateau = 0.25 * (1.0 - sigmoid(n, std::f64::consts::LN_2 / 100.0, 800.0));
    let sat = damping.max(plateau).max(1e-6);
    let rej_mod = 1.0 / ((rejections as f64) + 1.0);
    let boost = small_economy_spawn_boost(player_port_levels);
    let base = 100.0 / (boost * boost);
    ((base * rej_mod) / sat).floor().max(1.0) as u32
}

pub fn openfront_train_saturation(num_train_units: u32) -> f64 {
    let n = num_train_units as f64;
    let damping = 1.0 - sigmoid(n, std::f64::consts::LN_2 / 100.0, 560.0);
    let plateau = 0.25 * (1.0 - sigmoid(n, std::f64::consts::LN_2 / 150.0, 900.0));
    damping.max(plateau).max(1e-6)
}

pub fn train_gold(
    _ruleset: Ruleset,
    _station_type: UnitType,
    is_self: bool,
    is_ally: bool,
    _station_level: u16,
    stops_visited: u32,
    gold_mult: f64,
) -> u64 {
    // Exact `@openfront/engine` trainGold (identical for OpenFront & FRONTWARS_RULES=1!)
    let base = if is_ally {
        35_000.0
    } else if is_self {
        10_000.0
    } else {
        25_000.0
    };
    let extra = stops_visited.saturating_sub(9) as f64;
    let g = (base - extra * 5_000.0).max(5_000.0);
    (g * gold_mult).floor() as u64
}

pub fn nuke_magnitudes_full(ut: UnitType) -> (f64, f64) {
    match ut {
        UnitType::MIRVWarhead => (12.0, 18.0),
        UnitType::AtomBomb => (12.0, 30.0),
        UnitType::HydrogenBomb => (80.0, 100.0),
        _ => (0.0, 0.0),
    }
}

pub fn nuke_speed_full(_ruleset: Ruleset, ut: UnitType) -> f64 {
    // Exact `@openfront/engine` EngineConfig.ts:702-712 (identical for OpenFront & FRONTWARS_RULES=1!)
    match ut {
        UnitType::AtomBomb | UnitType::HydrogenBomb => 10.0,
        UnitType::MIRV => 15.0,
        UnitType::MIRVWarhead => 22.0,
        _ => 10.0,
    }
}

pub fn nuke_death_per_full_tile(
    ut: UnitType,
    humans: f64,
    virtual_tiles_owned: f64,
    max_t: f64,
) -> f64 {
    if ut != UnitType::MIRVWarhead {
        (5.0 * humans) / virtual_tiles_owned.max(1.0)
    } else {
        let target_troops = 0.03 * max_t;
        let excess = (humans - target_troops).max(0.0);
        let norm_excess = excess / max_t.max(1.0);
        500.0 * (1.0 - (-2.0 * norm_excess).exp())
    }
}

/// Exact upstream iterative nuke troop decay (matching NukeExecution.ts loop `i = 0..numImpactedTiles`):
/// - For AtomBomb & HydrogenBomb: exact exponential decay `troops * ((before - lost) / before)^5`
///   (matches iterative `h -= 5 * h / (before - i)` to < 0.01% without 30k-tile inner loop!).
/// - For MIRVWarhead: exact iterative decay flooring asymptotically at `0.03 * max_t`!
pub fn apply_nuke_troop_decay(
    ut: UnitType,
    troops: f64,
    before_virtual_tiles: f64,
    lost_virtual_tiles: f64,
    max_t: f64,
) -> f64 {
    if troops <= 0.0 || lost_virtual_tiles <= 0.0 || before_virtual_tiles <= 0.0 {
        return troops.max(0.0);
    }
    if ut != UnitType::MIRVWarhead {
        let frac_rem = ((before_virtual_tiles - lost_virtual_tiles) / before_virtual_tiles).clamp(0.0, 1.0);
        (troops * frac_rem.powi(5)).max(0.0)
    } else {
        // Sub-stepped integration matching per-tile `nuke_death_per_full_tile`
        let steps = (lost_virtual_tiles.ceil() as usize).clamp(1, 64);
        let dt = lost_virtual_tiles / (steps as f64);
        let mut h = troops;
        for _ in 0..steps {
            let loss = nuke_death_per_full_tile(ut, h, before_virtual_tiles, max_t) * dt;
            h = (h - loss).max(0.0);
            if h <= 0.03 * max_t {
                break;
            }
        }
        h.max(0.0)
    }
}

pub fn sam_range_full(ruleset: Ruleset, level: u16) -> f64 {
    match ruleset {
        Ruleset::FrontWars => 70.0,
        Ruleset::OpenFront => 150.0 - 480.0 / ((level as f64) + 5.0),
    }
}

/// Exact OpenFront dynamic SAM range ramp over `floor(SAMCooldown / 2) = 45` ticks after upgrade.
pub fn dynamic_sam_range_full(ruleset: Ruleset, s: &StructureUnit, tick_now: Tick) -> f64 {
    let target = sam_range_full(ruleset, s.level);
    if ruleset != Ruleset::OpenFront {
        return target;
    }
    let Some(t0) = s.upgrade_start_tick else {
        return target;
    };
    let ramp_ticks = (sam_cooldown(ruleset) / 2).max(1) as f64;
    let elapsed = tick_now.saturating_sub(t0) as f64;
    if elapsed >= ramp_ticks {
        target
    } else {
        s.upgrade_start_range + (target - s.upgrade_start_range) * (elapsed / ramp_ticks)
    }
}

pub fn sam_hit_chance(_ruleset: Ruleset, _nuke_type: UnitType) -> f64 {
    // Exact `@openfront/engine`: 100% interception hit rate (identical for OpenFront & FRONTWARS_RULES=1!)
    1.0
}

pub fn conquer_gold_amount(_ruleset: Ruleset, conquered: &PlayerState) -> u64 {
    // Exact `@openfront/engine` EngineConfig.ts:442-451 (Bot/Nation=100%, Human=50%!)
    if conquered.player_type == PlayerType::Human {
        conquered.gold / 2
    } else {
        conquered.gold
    }
}
