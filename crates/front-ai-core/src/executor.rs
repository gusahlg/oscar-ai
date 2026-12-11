use crate::features::*;
use crate::start_net::{extract_start_features_from_sim, heuristic_score_candidates, StartLocationNet};
use crate::strategy_net::{SamplingConfig, StrategyDecision, StrategyNet};
use front_sim::bots::{
    find_best_defense_post_tile, find_best_factory_tile, find_best_interior_tile,
    find_best_nuke_target, find_best_port_tile, find_best_sam_tile, find_upgradable_structure,
};
use front_sim::{GameAction, GameSim, PlayerId, PlayerType, UnitType};
use std::path::Path;

/// Safe interior tile for City / Missile Silo that ALSO clusters within rail & SAM range (`<= 65` virtual tiles)
/// of our existing core hub so 1-2 SAMs protect the entire metropolis and every Factory connects to every City!
fn find_best_hub_interior_tile(sim: &GameSim, pid: PlayerId) -> Option<u32> {
    let candidates = sim.sample_owned_tiles(pid, 48);
    if candidates.is_empty() {
        return None;
    }
    let min_d2 = (sim.map.scaled_radius(15.0).powi(2)) as i64;
    let rail_r = sim.map.scaled_radius(65.0);
    let rail_r2 = (rail_r * rail_r) as i64;
    let bt = &sim.players[pid as usize].border_tiles;
    let b_step = (bt.len() / 24).max(1);

    let hub_structs: Vec<(u32, UnitType, u16)> = sim
        .structures
        .iter()
        .filter(|s| {
            s.alive
                && s.owner == pid
                && matches!(
                    s.unit_type,
                    UnitType::City | UnitType::Factory | UnitType::Port | UnitType::SAMLauncher
                )
        })
        .map(|s| (s.tile, s.unit_type, s.level))
        .collect();

    let mut best: Option<(f64, u32)> = None;
    for &t in &candidates {
        if sim.structures.iter().any(|s| s.alive && sim.map.dist_sq(s.tile, t) < min_d2) {
            continue;
        }
        let mut min_b_d2 = i64::MAX;
        for &b in bt.iter().step_by(b_step) {
            let d2 = sim.map.dist_sq(t, b);
            if d2 < min_b_d2 {
                min_b_d2 = d2;
            }
        }
        let border_safety = (min_b_d2 as f64).sqrt().min(sim.map.scaled_radius(45.0));
        let mut hub_bonus = 0.0f64;
        for &(st, ut, lvl) in &hub_structs {
            if sim.map.dist_sq(st, t) <= rail_r2 {
                hub_bonus += match ut {
                    UnitType::SAMLauncher => 28.0,
                    UnitType::Factory => 16.0 * (lvl as f64).min(4.0),
                    UnitType::City | UnitType::Port => 10.0 * (lvl as f64).min(3.0),
                    _ => 0.0,
                };
            }
        }
        let score = border_safety * 1.4 + hub_bonus;
        if best.map_or(true, |(bs, _)| score > bs) {
            best = Some((score, t));
        }
    }
    best.map(|(_, t)| t).or_else(|| find_best_interior_tile(sim, pid))
}

/// Target the single densest cluster of enemy structures (for SAM-baiting Atom Bombs, Hydrogen Bombs, & MIRVs!),
/// avoiding redundant blast overlap with our own in-flight nukes unless SAM-baiting!
fn find_densest_enemy_core(sim: &GameSim, pid: PlayerId, target_id: PlayerId, allow_overlap: bool) -> Option<u32> {
    let cluster_r2 = (sim.map.scaled_radius(40.0).powi(2)) as i64;
    let overlap_r2 = (sim.map.scaled_radius(32.0).powi(2)) as i64;
    let my_inflight: Vec<u32> = if allow_overlap {
        Vec::new()
    } else {
        sim.nukes
            .iter()
            .filter(|n| n.alive && n.owner == pid)
            .map(|n| n.dst_tile)
            .collect()
    };
    let mut best: Option<(f64, u32)> = None;
    for s in &sim.structures {
        if !s.alive || s.owner != target_id {
            continue;
        }
        let mut val = 0.0;
        for other in &sim.structures {
            if other.alive && other.owner == target_id && sim.map.dist_sq(s.tile, other.tile) <= cluster_r2 {
                val += match other.unit_type {
                    UnitType::City => 40.0 * (other.level as f64),
                    UnitType::MissileSilo => 55.0 * (other.level as f64),
                    UnitType::Factory | UnitType::Port => 28.0 * (other.level as f64),
                    UnitType::SAMLauncher => 30.0 * (other.level as f64),
                    _ => 10.0,
                };
            }
        }
        if !allow_overlap && my_inflight.iter().any(|&nt| sim.map.dist_sq(nt, s.tile) <= overlap_r2) {
            val *= 0.15;
        }
        if best.map_or(true, |(bs, _)| val > bs) {
            best = Some((val, s.tile));
        }
    }
    best.map(|(_, t)| t)
        .or_else(|| find_best_nuke_target(sim, pid, Some(target_id), false))
}

/// Pick the highest-value ready structure of `ut` to upgrade:
/// strongly prefers structures inside our backline rail cluster (within 80 tiles of our own Cities/Ports/Factories)
/// so upgraded Cities/Ports/Factories compound `train_gold = base * (level + 1)` inside 1-2 SAM domes!
fn find_best_cluster_upgrade(sim: &GameSim, pid: PlayerId, ut: UnitType) -> Option<u32> {
    let rail_r = sim.map.scaled_radius(match sim.config.ruleset {
        front_sim::Ruleset::FrontWars => 80.0,
        front_sim::Ruleset::OpenFront => 110.0,
    });
    let rail_r2 = (rail_r * rail_r) as i64;
    let sam_r = sim.map.scaled_radius(front_sim::rules::sam_range_full(sim.config.ruleset, 1));
    let sam_r2 = (sam_r * sam_r) as i64;

    let mut best: Option<(f64, u32)> = None;
    for s in &sim.structures {
        if !s.is_ready() || s.owner != pid || s.unit_type != ut {
            continue;
        }
        let mut sc = 0.0f64;
        // Count nearby own/allied rail stations (Cities/Ports/Factories)
        for other in &sim.structures {
            if !other.alive || other.id == s.id {
                continue;
            }
            if other.owner == pid || sim.is_allied(pid, other.owner) {
                let d2 = sim.map.dist_sq(s.tile, other.tile);
                if matches!(other.unit_type, UnitType::City | UnitType::Port | UnitType::Factory) && d2 <= rail_r2 {
                    sc += if sim.is_allied(pid, other.owner) { 4.0 } else { 2.5 } * (other.level as f64);
                }
                if other.owner == pid && other.unit_type == UnitType::SAMLauncher && d2 <= sam_r2 {
                    sc += 6.0;
                }
            }
        }
        // Prefer stacking a core hub (higher level = bigger train payout!) up to level 8, then balance
        if s.level < 8 {
            sc += (s.level as f64) * 1.2;
        } else {
            sc -= (s.level as f64) * 0.5;
        }
        if best.map_or(true, |(bs, _)| sc > bs) {
            best = Some((sc, s.id));
        }
    }
    best.map(|(_, id)| id).or_else(|| find_upgradable_structure(sim, pid, ut))
}

/// Pick the highest-value ready SAM Launcher to upgrade (multi-shot capacity against 5-opponent nuke spam
/// AND expanded interception radius in OpenFrontIO!). Prefers the SAM shielding the most economic value.
fn find_best_sam_upgrade(sim: &GameSim, pid: PlayerId) -> Option<u32> {
    let mut best: Option<(f64, u32)> = None;
    for s in &sim.structures {
        if !s.is_ready() || s.owner != pid || s.unit_type != UnitType::SAMLauncher {
            continue;
        }
        let r = sim
            .map
            .scaled_radius(front_sim::rules::sam_range_full(sim.config.ruleset, s.level));
        let r2 = (r * r) as i64;
        let mut protected_val = 0.0f64;
        for other in &sim.structures {
            if other.alive && other.owner == pid && sim.map.dist_sq(s.tile, other.tile) <= r2 {
                protected_val += match other.unit_type {
                    UnitType::City => 3.0 * (other.level as f64),
                    UnitType::MissileSilo => 3.5 * (other.level as f64),
                    UnitType::Factory | UnitType::Port => 2.0 * (other.level as f64),
                    _ => 0.0,
                };
            }
        }
        // Balance high protected value with spreading upgrades across key SAMs
        let score = protected_val / (s.level as f64).powf(0.45);
        if best.map_or(true, |(bs, _)| score > bs) {
            best = Some((score, s.id));
        }
    }
    best.map(|(_, id)| id)
        .or_else(|| find_upgradable_structure(sim, pid, UnitType::SAMLauncher))
}

/// Stateless compatibility wrapper for `execute_strategy_decision_with_state`.
pub fn execute_strategy_decision(
    sim: &mut GameSim,
    pid: PlayerId,
    obs: &StrategyObs,
    dec: StrategyDecision,
) -> Vec<GameAction> {
    let mut dummy = AgentRuntimeState::default();
    execute_strategy_decision_with_state(sim, pid, obs, dec, &mut dummy)
}

/// Translates a high-level `StrategyDecision` into exact, conflict-free `GameAction`s
/// with persistent `ReserveGoal` management, shared-budget enforcement, and conflict prevention!
pub fn execute_strategy_decision_with_state(
    sim: &mut GameSim,
    pid: PlayerId,
    obs: &StrategyObs,
    dec: StrategyDecision,
    state: &mut AgentRuntimeState,
) -> Vec<GameAction> {
    let mut executed = Vec::new();
    if sim.done || sim.spawn_phase_active || !sim.players[pid as usize].alive {
        return executed;
    }

    let mut fired_reserved_nuke = false;

    // Determine military target entity (if attacking) to avoid simultaneous attack+ally conflict
    let mil_attack_target: Option<PlayerId> = if dec.mil_action >= 2 && dec.mil_action < 2 + MAX_ENTITIES * 3 {
        let slot = (dec.mil_action - 2) % MAX_ENTITIES;
        if obs.entity_valid[slot] {
            Some(obs.entity_ids[slot])
        } else {
            None
        }
    } else {
        None
    };

    // 1. Joint Spending & Diplomacy Sequencing:
    //   1A) Diplomacy (BreakAlliance BEFORE Attack; AllianceRequest skips mil target)
    //   1B) Priority Superweapons (HydrogenBomb / MIRV / SAM-baiting Atom when gold >= H-Bomb+Atom)
    //   2)  Economy / ReserveGoal (so discretionary 750k Atoms NEVER drain gold out from under
    //       a chosen SAM/Factory/Silo/City or newly-initiated ReserveGoal!)
    //   2B) Discretionary Atom Bomb ONLY from remaining budget if no ReserveGoal is active!
    let mut deferred_atom_target: Option<PlayerId> = None;
    if dec.special_action > 0 && obs.special_mask[dec.special_action] {
        let s_act = dec.special_action - 1;
        let kind = s_act / MAX_ENTITIES;
        let slot = s_act % MAX_ENTITIES;
        if obs.entity_valid[slot] {
            let target_id = obs.entity_ids[slot];
            match kind {
                0 => {
                    let gold_now = sim.players[pid as usize].gold;
                    let bait_mode = gold_now >= sim.unit_cost(pid, UnitType::HydrogenBomb) + sim.unit_cost(pid, UnitType::AtomBomb);
                    if bait_mode {
                        if let Some(tile) = find_densest_enemy_core(sim, pid, target_id, true) {
                            let a = GameAction::BuildUnit {
                                unit_type: UnitType::AtomBomb,
                                tile,
                            };
                            if sim.apply_action(pid, a.clone()) {
                                executed.push(a);
                                state.atoms_fired += 1;
                            }
                        }
                    } else {
                        deferred_atom_target = Some(target_id);
                    }
                }
                1 => {
                    // Hydrogen Bomb: only target densest core directly if enemy SAMs are ACTUALLY on cooldown!
                    // Otherwise target best un-SAM'd cluster so we don't feed a 5M H-Bomb into a ready SAM!
                    let sam_on_cd = obs.entities[slot][30] > 0.45;
                    let target_tile = if sam_on_cd {
                        find_densest_enemy_core(sim, pid, target_id, true)
                    } else {
                        find_best_nuke_target(sim, pid, Some(target_id), true)
                            .or_else(|| find_densest_enemy_core(sim, pid, target_id, false))
                    };
                    if let Some(tile) = target_tile {
                        let a = GameAction::BuildUnit {
                            unit_type: UnitType::HydrogenBomb,
                            tile,
                        };
                        if sim.apply_action(pid, a.clone()) {
                            executed.push(a);
                            state.hydro_fired += 1;
                            if state.reserve_goal == ReserveGoal::Hydro {
                                state.complete_reserve();
                                fired_reserved_nuke = true;
                            }
                        }
                    }
                }
                2 => {
                    // MIRV: always smash the densest core!
                    if let Some(tile) = find_densest_enemy_core(sim, pid, target_id, true) {
                        let a = GameAction::BuildUnit {
                            unit_type: UnitType::MIRV,
                            tile,
                        };
                        if sim.apply_action(pid, a.clone()) {
                            executed.push(a);
                            state.mirv_fired += 1;
                            if state.reserve_goal == ReserveGoal::MIRV {
                                state.complete_reserve();
                                fired_reserved_nuke = true;
                            }
                        }
                    }
                }
                3 => {
                    // Propose / Accept Alliance (skip if we're attacking them this tick)
                    if mil_attack_target != Some(target_id) {
                        let a = GameAction::AllianceRequest { target: target_id };
                        if sim.apply_action(pid, a.clone()) {
                            executed.push(a);
                        }
                    }
                }
                4 => {
                    // Break Alliance
                    let a = GameAction::BreakAlliance { target: target_id };
                    if sim.apply_action(pid, a.clone()) {
                        executed.push(a);
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Economy Head (immediate builds/upgrades + persistent ReserveGoal intents!)
    if obs.econ_mask[dec.econ_action] {
        match dec.econ_action {
            0 => {
                // SaveGold / Keep active ReserveGoal
                if state.reserve_goal != ReserveGoal::None && !fired_reserved_nuke {
                    state.reserve_decisions_held = state.reserve_decisions_held.saturating_add(1);
                    if matches!(state.reserve_goal, ReserveGoal::Hydro | ReserveGoal::MIRV) {
                        let target_cost = state.target_cost(sim, pid);
                        if sim.players[pid as usize].gold >= target_cost {
                            state.reserve_ready_ticks = state.reserve_ready_ticks.saturating_add(1);
                        }
                    }
                }
            }
            12 => {
                // Initiate ReserveHydrogenBomb
                state.start_reserve(ReserveGoal::Hydro, sim.tick);
            }
            13 => {
                // Initiate ReserveMIRV
                state.start_reserve(ReserveGoal::MIRV, sim.tick);
            }
            14 => {
                // Cancel active ReserveGoal
                state.cancel_reserve();
            }
            _ => {
                let gold_now = sim.players[pid as usize].gold;
                let silo_cost = sim.unit_cost(pid, UnitType::MissileSilo);
                let sam_cost = sim.unit_cost(pid, UnitType::SAMLauncher);

                if dec.econ_action == 8 && gold_now < silo_cost {
                    state.start_reserve(ReserveGoal::Silo, sim.tick);
                } else if dec.econ_action == 9 && gold_now < sam_cost {
                    state.start_reserve(ReserveGoal::SAM, sim.tick);
                } else {
                    let econ_act = match dec.econ_action {
                        1 => find_best_hub_interior_tile(sim, pid)
                            .map(|tile| GameAction::BuildUnit { unit_type: UnitType::City, tile })
                            .or_else(|| {
                                find_best_cluster_upgrade(sim, pid, UnitType::City)
                                    .map(|unit_id| GameAction::UpgradeStructure { unit_id })
                            }),
                        2 => find_best_cluster_upgrade(sim, pid, UnitType::City)
                            .map(|unit_id| GameAction::UpgradeStructure { unit_id }),
                        3 => find_best_port_tile(sim, pid)
                            .map(|tile| GameAction::BuildUnit { unit_type: UnitType::Port, tile })
                            .or_else(|| {
                                find_best_cluster_upgrade(sim, pid, UnitType::Port)
                                    .map(|unit_id| GameAction::UpgradeStructure { unit_id })
                            }),
                        4 => find_best_cluster_upgrade(sim, pid, UnitType::Port)
                            .map(|unit_id| GameAction::UpgradeStructure { unit_id }),
                        5 => find_best_factory_tile(sim, pid)
                            .map(|tile| GameAction::BuildUnit { unit_type: UnitType::Factory, tile })
                            .or_else(|| {
                                find_best_cluster_upgrade(sim, pid, UnitType::Factory)
                                    .map(|unit_id| GameAction::UpgradeStructure { unit_id })
                            }),
                        6 => find_best_cluster_upgrade(sim, pid, UnitType::Factory)
                            .map(|unit_id| GameAction::UpgradeStructure { unit_id }),
                        7 => find_best_defense_post_tile(sim, pid)
                            .map(|tile| GameAction::BuildUnit { unit_type: UnitType::DefensePost, tile }),
                        8 => {
                            let silos = sim.players[pid as usize].owned_count(UnitType::MissileSilo);
                            if silos < 2 {
                                find_best_hub_interior_tile(sim, pid)
                                    .map(|tile| GameAction::BuildUnit { unit_type: UnitType::MissileSilo, tile })
                                    .or_else(|| {
                                        find_upgradable_structure(sim, pid, UnitType::MissileSilo)
                                            .map(|unit_id| GameAction::UpgradeStructure { unit_id })
                                    })
                            } else {
                                find_upgradable_structure(sim, pid, UnitType::MissileSilo)
                                    .map(|unit_id| GameAction::UpgradeStructure { unit_id })
                                    .or_else(|| {
                                        find_best_hub_interior_tile(sim, pid).map(|tile| GameAction::BuildUnit {
                                            unit_type: UnitType::MissileSilo,
                                            tile,
                                        })
                                    })
                            }
                        }
                        9 => {
                            // ALWAYS prioritize placing a NEW SAM covering uncovered economic value (never blocked at count>=3!)
                            find_best_sam_tile(sim, pid)
                                .map(|tile| GameAction::BuildUnit { unit_type: UnitType::SAMLauncher, tile })
                                .or_else(|| {
                                    find_best_sam_upgrade(sim, pid)
                                        .map(|unit_id| GameAction::UpgradeStructure { unit_id })
                                })
                        }
                        10 => {
                            // CRITICAL: OpenFrontIO `warshipSpawn(tile)` requires a WATER patrol tile
                            // on the same water component as a ready Port! Spread Warships intelligently across
                            // threatened/underserved oceans & ports instead of stacking all on Port #0!
                            let pref = sim.map.scaled_radius(10.0).round() as i32;
                            let near_r2 = (sim.map.scaled_radius(90.0).powi(2)) as i64;
                            let mut my_ws_by_comp: std::collections::HashMap<u16, usize> =
                                std::collections::HashMap::new();
                            let mut enemy_ws_by_comp: std::collections::HashMap<u16, usize> =
                                std::collections::HashMap::new();
                            for w in &sim.warships {
                                if !w.alive {
                                    continue;
                                }
                                let wc = sim.map.water_comp[w.tile as usize];
                                if wc == 0 {
                                    continue;
                                }
                                if w.owner == pid {
                                    *my_ws_by_comp.entry(wc).or_insert(0) += 1;
                                } else if !sim.is_allied(pid, w.owner) {
                                    *enemy_ws_by_comp.entry(wc).or_insert(0) += 1;
                                }
                            }
                            let mut best_ws: Option<(f64, u32)> = None;
                            for s in &sim.structures {
                                if !s.is_ready() || s.owner != pid || s.unit_type != UnitType::Port {
                                    continue;
                                }
                                let Some(wt) = sim.map.find_warship_patrol_water_tile(s.tile, pref) else {
                                    continue;
                                };
                                let wc = sim.map.water_comp[wt as usize];
                                let is_open_ocean = sim.map.is_ocean_shore(s.tile);
                                let my_in_comp = my_ws_by_comp.get(&wc).copied().unwrap_or(0) as f64;
                                let en_in_comp = enemy_ws_by_comp.get(&wc).copied().unwrap_or(0) as f64;
                                let near_friendly = sim
                                    .warships
                                    .iter()
                                    .filter(|w| {
                                        w.alive
                                            && w.owner == pid
                                            && sim.map.dist_sq(w.tile, wt) <= near_r2
                                    })
                                    .count() as f64;
                                let score = (if is_open_ocean { 20.0 } else { -20.0 })
                                    + (if my_in_comp == 0.0 { 10.0 } else { 0.0 })
                                    + en_in_comp.min(4.0) * 3.5
                                    - my_in_comp * 3.0
                                    - near_friendly * 2.5;
                                if best_ws.map_or(true, |(bs, _)| score > bs) {
                                    best_ws = Some((score, wt));
                                }
                            }
                            best_ws.map(|(_, water_tile)| GameAction::BuildUnit {
                                unit_type: UnitType::Warship,
                                tile: water_tile,
                            })
                        }
                        11 => find_best_sam_upgrade(sim, pid)
                            .map(|unit_id| GameAction::UpgradeStructure { unit_id }),
                        _ => None,
                    };
                    if let Some(a) = econ_act {
                        if sim.apply_action(pid, a.clone()) {
                            executed.push(a);
                            if dec.econ_action == 5 || dec.econ_action == 6 {
                                state.factories_built += 1;
                            } else if dec.econ_action == 8 {
                                state.silos_built += 1;
                                if state.reserve_goal == ReserveGoal::Silo {
                                    state.complete_reserve();
                                }
                            } else if dec.econ_action == 9 || dec.econ_action == 11 {
                                state.sams_built += 1;
                                if state.reserve_goal == ReserveGoal::SAM {
                                    state.complete_reserve();
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2B. Discretionary Atom Bomb ONLY from remaining budget when no ReserveGoal is active!
    if let Some(target_id) = deferred_atom_target {
        if state.reserve_goal == ReserveGoal::None
            && sim.players[pid as usize].gold >= sim.unit_cost(pid, UnitType::AtomBomb)
        {
            let target_tile = find_best_nuke_target(sim, pid, Some(target_id), true)
                .or_else(|| find_densest_enemy_core(sim, pid, target_id, false));
            if let Some(tile) = target_tile {
                let a = GameAction::BuildUnit {
                    unit_type: UnitType::AtomBomb,
                    tile,
                };
                if sim.apply_action(pid, a.clone()) {
                    executed.push(a);
                    state.atoms_fired += 1;
                }
            }
        }
    }

    // 3. Military Head
    if dec.mil_action > 0 && obs.mil_mask[dec.mil_action] {
        let ratio = RATIO_BUCKETS[dec.ratio_action.min(NUM_RATIO_ACTIONS - 1)];
        let troops = sim.players[pid as usize].troops;
        let send_troops = if troops >= 100.0 {
            (troops * ratio).floor().max(100.0).min(troops.floor()) as u64
        } else {
            0
        };

        match dec.mil_action {
            1 => {
                // Expand Terra Nullius: land border attack if adjacent to TN, else amphibious island-hop to neutral shore!
                if send_troops >= 100 {
                    let has_land_tn = sim.border_neighbors(pid).contains_key(&0);
                    if has_land_tn {
                        let a = GameAction::Attack {
                            target: 0,
                            troops: send_troops,
                        };
                        if sim.apply_action(pid, a.clone()) {
                            executed.push(a);
                        }
                    } else if send_troops >= 300 {
                        if let Some(dst_tile) = find_best_naval_landing_tile(sim, pid, 0) {
                            let a = GameAction::BoatAttack {
                                dst_tile,
                                troops: send_troops,
                            };
                            if sim.apply_action(pid, a.clone()) {
                                executed.push(a);
                            }
                        }
                    }
                }
            }
            2..=17 => {
                // Standard Land Attack on Entity slot
                let slot = dec.mil_action - 2;
                if obs.entity_valid[slot] && send_troops >= 100 {
                    let target = obs.entity_ids[slot];
                    let t_tiles = sim.players[target as usize].num_tiles_owned;
                    let a = GameAction::Attack {
                        target,
                        troops: send_troops,
                    };
                    if sim.apply_action(pid, a.clone()) {
                        state.record_offensive_commit(target, send_troops as f64, t_tiles, sim.tick);
                        executed.push(a);
                    }
                }
            }
            18..=33 => {
                // Encircle / Flanking Assault on Entity slot:
                // If target borders Terra Nullius near us, expand TN first to tighten encirclement,
                // else commit decisive pincer land assault!
                let slot = dec.mil_action - 18;
                if obs.entity_valid[slot] && send_troops >= 100 {
                    let target = obs.entity_ids[slot];
                    let t_tiles = sim.players[target as usize].num_tiles_owned;
                    let enc = obs.entities[slot][17];
                    let (eff_target, eff_troops) = if enc > 0.35
                        && enc < 0.85
                        && obs.mil_mask[1]
                        && sim.players[target as usize].player_type == PlayerType::Bot
                    {
                        (0, (send_troops / 2).max(150))
                    } else {
                        (target, send_troops)
                    };
                    let a = GameAction::Attack {
                        target: eff_target,
                        troops: eff_troops,
                    };
                    if sim.apply_action(pid, a.clone()) {
                        if eff_target != 0 {
                            state.record_offensive_commit(eff_target, eff_troops as f64, t_tiles, sim.tick);
                        }
                        executed.push(a);
                    }
                }
            }
            34..=49 => {
                // Amphibious Boat Landing on Entity slot's most vulnerable shore
                let slot = dec.mil_action - 34;
                if obs.entity_valid[slot] && send_troops >= 300 {
                    let target = obs.entity_ids[slot];
                    let t_tiles = sim.players[target as usize].num_tiles_owned;
                    if let Some(dst_tile) = find_best_naval_landing_tile(sim, pid, target) {
                        let a = GameAction::BoatAttack {
                            dst_tile,
                            troops: send_troops,
                        };
                        if sim.apply_action(pid, a.clone()) {
                            state.record_offensive_commit(target, send_troops as f64, t_tiles, sim.tick);
                            executed.push(a);
                        }
                    }
                }
            }
            50 => {
                // Cancel / Retreat weakest/stalled active PvP attack
                let worst_target = sim
                    .attacks
                    .iter()
                    .filter(|a| a.active && a.attacker == pid && a.target != 0 && !a.retreating)
                    .min_by(|a, b| {
                        let ra = a.troops / sim.players[a.target as usize].troops.max(1.0);
                        let rb = b.troops / sim.players[b.target as usize].troops.max(1.0);
                        ra.total_cmp(&rb)
                    })
                    .map(|a| a.target);
                if let Some(t) = worst_target {
                    let a = GameAction::CancelAttack { target: t };
                    if sim.apply_action(pid, a.clone()) {
                        executed.push(a);
                    }
                }
            }
            51 => {
                // Counter-attack largest incoming bordering threat (1-for-1 cancellation!)
                let inc = sim.incoming_attacks_map(pid);
                let nbrs = sim.border_neighbors(pid);
                if let Some((&aid, &inc_t)) = inc
                    .iter()
                    .filter(|&(&aid, _)| nbrs.contains_key(&aid) && !sim.is_allied(pid, aid))
                    .max_by(|a, b| a.1.total_cmp(b.1))
                {
                    let counter = (inc_t * 1.05).min(troops * ratio).floor() as u64;
                    if counter >= 100 {
                        let a = GameAction::Attack {
                            target: aid,
                            troops: counter,
                        };
                        if sim.apply_action(pid, a.clone()) {
                            executed.push(a);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    executed
}

fn find_best_naval_landing_tile(sim: &GameSim, pid: PlayerId, target: PlayerId) -> Option<u32> {
    // Filter by target AND ANY shared water component FIRST (handles narrow isthmuses cleanly!),
    // then score up to 64 valid landing tiles by true shore-to-shore travel distance, enemy Warship avoidance,
    // DefensePost avoidance, terrain speed, and proximity to undefended enemy cities/ports!
    let mut my_wcomps: std::collections::HashSet<u16> = std::collections::HashSet::new();
    let mut my_shores: Vec<(f64, f64)> = Vec::new();
    for &sh in &sim.map.shore_tiles {
        if sim.owner(sh) == pid {
            let (wcs, cnt) = sim.map.adjacent_water_comps(sh);
            for &wc in &wcs[..cnt] {
                my_wcomps.insert(wc);
            }
            let (sx, sy) = sim.map.coords(sh);
            my_shores.push((sx as f64, sy as f64));
        }
    }
    if my_wcomps.is_empty() {
        return None;
    }
    let valid_shores: Vec<u32> = sim
        .map
        .shore_tiles
        .iter()
        .copied()
        .filter(|&sh| {
            if sim.owner(sh) != target {
                return false;
            }
            let (wcs, cnt) = sim.map.adjacent_water_comps(sh);
            wcs[..cnt].iter().any(|wc| my_wcomps.contains(wc))
        })
        .collect();
    if valid_shores.is_empty() {
        return None;
    }

    let my_shore_step = (my_shores.len() / 24).max(1);
    let my_shores_sampled: Vec<(f64, f64)> = my_shores.into_iter().step_by(my_shore_step).collect();
    let map_diag = ((sim.map.width as f64).powi(2) + (sim.map.height as f64).powi(2))
        .sqrt()
        .max(1.0);
    let dp_r2 = (sim.map.scaled_radius(30.0).powi(2)) as i64;
    let warship_r2 = (sim.map.scaled_radius(130.0).powi(2)) as i64;
    let step = (valid_shores.len() / 64).max(1);
    let mut best: Option<(f64, u32)> = None;
    for &sh in valid_shores.iter().step_by(step) {
        let has_dp = target != 0
            && sim.structures.iter().any(|s| {
                s.is_ready()
                    && s.owner == target
                    && s.unit_type == UnitType::DefensePost
                    && sim.map.dist_sq(s.tile, sh) <= dp_r2
            });
        let near_enemy_warship = sim.warships.iter().any(|w| {
            w.alive
                && w.owner != pid
                && !sim.is_allied(pid, w.owner)
                && sim.map.dist_sq(w.tile, sh) <= warship_r2
        });
        let (sx, sy) = sim.map.coords(sh);
        let min_d2 = my_shores_sampled
            .iter()
            .map(|&(mx, my)| (sx as f64 - mx).powi(2) + (sy as f64 - my).powi(2))
            .fold(f64::INFINITY, f64::min);
        let dist_norm = min_d2.sqrt() / map_diag;
        let terrain_sc = match sim.map.terrain_type(sh) {
            front_sim::TerrainType::Plains => 2.2,
            front_sim::TerrainType::Highland => 1.0,
            _ => -0.5,
        };
        let sc = (if has_dp { -6.0 } else { 3.0 })
            + (if near_enemy_warship { -5.0 } else { 0.0 })
            + terrain_sc
            - dist_norm * 5.5;
        if best.map_or(true, |(bs, _)| sc > bs) {
            best = Some((sc, sh));
        }
    }
    best.map(|(_, t)| t)
}

/// Complete Pure-Rust AI Agent combining StartLocationNet + StrategyNet + Tactical Execution Engine!
#[derive(Debug, Clone)]
pub struct FrontAiAgent {
    pub start_net: Option<StartLocationNet>,
    pub strategy_net: Option<StrategyNet>,
    pub decision_interval: u32,
}

impl FrontAiAgent {
    pub fn load(start_weights: Option<&Path>, strategy_weights: Option<&Path>) -> Result<Self, anyhow::Error> {
        let start_net = match start_weights {
            Some(p) if p.exists() => Some(StartLocationNet::load(p)?),
            _ => None,
        };
        let strategy_net = match strategy_weights {
            Some(p) if p.exists() => Some(StrategyNet::load(p)?),
            _ => None,
        };
        Ok(Self {
            start_net,
            strategy_net,
            decision_interval: 6,
        })
    }

    pub fn pick_spawn(&self, sim: &GameSim, pid: PlayerId) -> Option<u32> {
        let feats = extract_start_features_from_sim(sim, pid);
        if let Some(ref net) = self.start_net {
            net.pick_best_tile(&feats)
        } else {
            let sc = heuristic_score_candidates(&feats);
            sc.iter()
                .enumerate()
                .filter(|&(i, _)| feats.candidate_valid[i])
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| feats.candidate_tiles[i])
        }
    }

    pub fn decide_with_state(
        &self,
        sim: &GameSim,
        pid: PlayerId,
        state: &mut AgentRuntimeState,
    ) -> (StrategyObs, StrategyDecision) {
        let obs = extract_strategy_obs_with_state(sim, pid, state);
        let dec = if let Some(ref net) = self.strategy_net {
            net.select_greedy(&obs)
        } else {
            grandmaster_teacher_decision(sim, pid, &obs)
        };
        (obs, dec)
    }

    pub fn decide_with_sampling(
        &self,
        sim: &GameSim,
        pid: PlayerId,
        state: &mut AgentRuntimeState,
        cfg: SamplingConfig,
        rng: &mut impl rand::Rng,
    ) -> (StrategyObs, StrategyDecision) {
        let obs = extract_strategy_obs_with_state(sim, pid, state);
        let dec = if let Some(ref net) = self.strategy_net {
            net.select_with_config(&obs, cfg, rng)
        } else {
            grandmaster_teacher_decision(sim, pid, &obs)
        };
        (obs, dec)
    }

    pub fn decide(&self, sim: &GameSim, pid: PlayerId) -> (StrategyObs, StrategyDecision) {
        let mut dummy = AgentRuntimeState::default();
        self.decide_with_state(sim, pid, &mut dummy)
    }

    pub fn step_with_state(
        &self,
        sim: &mut GameSim,
        pid: PlayerId,
        state: &mut AgentRuntimeState,
    ) -> Vec<GameAction> {
        if sim.done {
            return Vec::new();
        }
        if sim.spawn_phase_active {
            if !sim.players[pid as usize].has_spawned {
                if let Some(tile) = self.pick_spawn(sim, pid) {
                    let a = GameAction::Spawn { tile };
                    if sim.apply_action(pid, a.clone()) {
                        return vec![a];
                    }
                }
            }
            return Vec::new();
        }
        if !sim.players[pid as usize].alive || sim.tick % self.decision_interval != 0 {
            return Vec::new();
        }
        let (obs, dec) = self.decide_with_state(sim, pid, state);
        execute_strategy_decision_with_state(sim, pid, &obs, dec, state)
    }

    pub fn step(&self, sim: &mut GameSim, pid: PlayerId) -> Vec<GameAction> {
        let mut dummy = AgentRuntimeState::default();
        self.step_with_state(sim, pid, &mut dummy)
    }
}

/// High-Elo Grandmaster Tactical Teacher operating inside the EXACT same factored action space
/// as `StrategyNet`! Used for:
/// 1) Behavioral-Cloning warm-start so PPO starts strong from step 0 (including late-game SAM/MIRV!)
/// 2) Strong baseline sanity check verifying our action space has the expressiveness to crush Experts!
pub fn grandmaster_teacher_decision(sim: &GameSim, pid: PlayerId, obs: &StrategyObs) -> StrategyDecision {
    let p = &sim.players[pid as usize];
    let max_t = sim.max_troops(pid).max(1.0);
    let troops = p.troops;
    let troop_ratio = troops / max_t;
    let gold = p.gold;
    let incoming = sim.incoming_attacks_map(pid);
    let outgoing = sim.outgoing_attacks_map(pid);
    let total_in: f64 = incoming.values().sum();

    let cities = p.owned_count(UnitType::City);
    let ports = p.owned_count(UnitType::Port);
    let factories = p.owned_count(UnitType::Factory);
    let dps = p.owned_count(UnitType::DefensePost);
    let silos = p.owned_count(UnitType::MissileSilo);
    let sams = p.owned_count(UnitType::SAMLauncher);
    let warships = p.owned_count(UnitType::Warship);

    let city_structs = sim.structures.iter().filter(|s| s.alive && s.owner == pid && s.unit_type == UnitType::City).count();
    let port_structs = sim.structures.iter().filter(|s| s.alive && s.owner == pid && s.unit_type == UnitType::Port).count();
    let fac_structs = sim.structures.iter().filter(|s| s.alive && s.owner == pid && s.unit_type == UnitType::Factory).count();

    let non_fallout = sim.non_fallout_land().max(1) as f64;
    let my_share = (p.num_tiles_owned as f64) / non_fallout;
    let covered_econ_frac = obs.global[60] as f64; // Level-weighted SAM coverage across Cities/Factories/Ports/Silos!
    let hostile_nbr_count = (obs.global[97] * 6.0).round() as usize;

    let any_enemy_has_silo = sim.structures.iter().any(|s| {
        s.alive && s.owner != pid && s.unit_type == UnitType::MissileSilo && !sim.is_allied(pid, s.owner)
    });
    // Coverage-driven SAM Umbrella (balanced: 4-8 SAMs covering core hubs, NOT 18 SAMs starving Factories/H-Bombs!):
    let max_desired_sams = (2 + (my_share * 14.0) as u32).clamp(2, 8);
    let need_new_sam_site = (any_enemy_has_silo || my_share > 0.14 || cities >= 5)
        && cities >= 3
        && (ports + factories) >= 2
        && sams < max_desired_sams
        && (sams == 0 || covered_econ_frac < 0.72);
    let desired_sam_levels = if any_enemy_has_silo {
        (2 + (my_share * 16.0) as u32).clamp(2, 10)
    } else if my_share > 0.20 || cities >= 7 {
        (1 + (my_share * 10.0) as u32).clamp(1, 5)
    } else {
        0
    };
    let need_sam_upgrade = !need_new_sam_site
        && any_enemy_has_silo
        && sams < desired_sam_levels
        && obs.econ_mask[11];
    let need_sam_urgently = any_enemy_has_silo
        && cities >= 3
        && (ports + factories) >= 2
        && sams < max_desired_sams
        && (sams == 0 || covered_econ_frac < 0.50);

    // --- 1. Special Head (H-Bomb/MIRV Superweapons, Targeted SAM-Baiting, & Aggressive Endgame Diplomacy!) ---
    let mut special_action = 0usize;

    let mut best_mirv: Option<(f32, usize)> = None;
    let mut best_hydro: Option<(f32, usize)> = None;
    let mut best_atom: Option<(f32, usize)> = None;
    let mut best_ally: Option<(f32, usize)> = None;
    let mut best_betray: Option<(f32, usize)> = None;

    let active_allies = sim.alliances.iter().filter(|a| a.a == pid || a.b == pid).count();
    let alive_non_bots = sim
        .players
        .iter()
        .skip(1)
        .filter(|q| q.alive && q.player_type != PlayerType::Bot)
        .count();

    let hydro_cost = sim.unit_cost(pid, UnitType::HydrogenBomb);
    let atom_cost = sim.unit_cost(pid, UnitType::AtomBomb);
    let mirv_cost = sim.unit_cost(pid, UnitType::MIRV);
    let ready_silos = (obs.global[18] * 5.0).round() as u32;
    let planning_mirv = my_share > 0.28
        && silos >= 2
        && covered_econ_frac >= 0.78
        && alive_non_bots >= 3
        && gold >= 8_000_000
        && gold < mirv_cost;

    for slot in 0..MAX_ENTITIES {
        if !obs.entity_valid[slot] {
            continue;
        }
        let eid = obs.entity_ids[slot];
        let e = &obs.entities[slot];
        let is_bot = e[1] > 0.5;
        let is_border = e[4] > 0.5;
        let is_allied = e[5] > 0.5;
        let has_req = e[6] > 0.5;
        let is_traitor = e[7] > 0.5;
        let q_share = e[10];
        let q_silos = e[21] * 4.0;
        let q_sams = e[22] * 4.0;
        let nuke_val = e[23];
        let is_leader = e[27] > 0.5;
        let target_in_flight_nuke = e[31] > 0.5;
        let sam_on_cd = e[30] > 0.45;

        // MIRV: annihilate the strongest rival when affordable!
        if obs.special_mask[1 + MAX_ENTITIES * 2 + slot] && (is_leader || q_share > 0.08 || q_silos >= 1.0) {
            let sc = q_share * 10.0 + nuke_val * 2.5 + q_silos * 1.5 + if is_leader { 4.0 } else { 0.0 };
            if best_mirv.map_or(true, |(bs, _)| sc > bs) {
                best_mirv = Some((sc, 1 + MAX_ENTITIES * 2 + slot));
            }
        }
        // Hydrogen Bomb: devastating wipe against any major rival, silo power, or overseas fortress!
        // Targeted SAM-baiting: only check in-flight nuke targeting THIS entity (`e[31]`)!
        let bait_first = q_sams >= 0.5
            && !sam_on_cd
            && !target_in_flight_nuke
            && ready_silos >= 2
            && gold >= hydro_cost + atom_cost;
        if obs.special_mask[1 + MAX_ENTITIES + slot]
            && !planning_mirv
            && !bait_first
            && (is_leader || q_share > 0.03 || q_silos >= 1.0 || nuke_val > 0.25)
        {
            let sc = q_share * 8.0
                + nuke_val * 4.5
                + q_silos * 2.5
                + if is_border { 2.5 } else { 0.0 }
                + if is_leader { 3.0 } else { 0.0 }
                + if sam_on_cd || q_sams < 0.5 { 3.0 } else { 0.0 };
            if best_hydro.map_or(true, |(bs, _)| sc > bs) {
                best_hydro = Some((sc, 1 + MAX_ENTITIES + slot));
            }
        }
        // SAM-baiting Atom Bomb directly before H-Bomb, OR high-ROI Atom strike ONLY when SAM dome is solid & gold surplus!
        let sam_bait_atom = bait_first && (is_leader || q_share > 0.05 || q_silos >= 1.0);
        let surgical_atom = !need_new_sam_site
            && !need_sam_urgently
            && !planning_mirv
            && covered_econ_frac >= 0.72
            && sams >= 1
            && cities >= 4
            && q_sams < 0.5
            && (q_silos >= 1.0 || nuke_val > 0.22 || (is_border && e[18] > 0.15))
            && gold >= atom_cost + 800_000
            && (sim.tick % 48 < 8);
        if obs.special_mask[1 + slot] && (sam_bait_atom || surgical_atom) {
            let sc = (if sam_bait_atom { 20.0 } else { 0.0 })
                + q_share * 6.0
                + nuke_val * 4.0
                + q_silos * 3.0
                + if is_border { 2.5 } else { 0.0 };
            if best_atom.map_or(true, |(bs, _)| sc > bs) {
                best_atom = Some((sc, 1 + slot));
            }
        }
        // FFA Diplomacy: NEVER box yourself in or protect allies once we can sweep the map!
        let max_allies = if my_share > 0.34 {
            0
        } else if alive_non_bots > 10 {
            1
        } else if alive_non_bots >= 5 {
            1
        } else if alive_non_bots >= 3 {
            1
        } else {
            0
        };
        let is_nation = e[2] > 0.5;
        let has_other_hostile_border = (0..MAX_ENTITIES).any(|s2| {
            obs.entity_valid[s2]
                && s2 != slot
                && obs.entities[s2][4] > 0.5
                && obs.entities[s2][5] < 0.5
        });
        if obs.special_mask[1 + MAX_ENTITIES * 3 + slot]
            && max_allies > 0
            && !is_bot
            && !is_traitor
            && my_share < 0.32
            && active_allies < max_allies
            && (has_other_hostile_border || obs.mil_mask[1])
            && (!is_nation || (q_share as f64) >= my_share * 0.90)
            && (has_req || (is_border && sim.tick > sim.start_tick + 120))
        {
            let sc = q_share * 5.0 + if has_req { 3.0 } else { 0.0 } + if is_border { 2.0 } else { 0.0 };
            if best_ally.map_or(true, |(bs, _)| sc > bs) {
                best_ally = Some((sc, 1 + MAX_ENTITIES * 3 + slot));
            }
        }
        // Break alliance ruthlessly when:
        // (1) Last 3 players remain, OR
        // (2) Dominant lead (>34% land) & target is weaker or we have no other land border, OR
        // (3) Boxed in behind allies!
        let boxed_in_by_allies = is_border
            && !obs.mil_mask[1]
            && !has_other_hostile_border
            && troop_ratio > 0.45;
        if obs.special_mask[1 + MAX_ENTITIES * 4 + slot]
            && is_allied
            && (alive_non_bots <= 3
                || (my_share > 0.34 && (hostile_nbr_count == 0 || sim.players[eid as usize].troops < troops * 0.72))
                || boxed_in_by_allies)
        {
            let b_sc = (10.0 - sim.players[eid as usize].troops / troops.max(1.0)) as f32;
            if best_betray.map_or(true, |(bs, _)| b_sc > bs) {
                best_betray = Some((b_sc, 1 + MAX_ENTITIES * 4 + slot));
            }
        }
    }

    if let Some((_, a)) = best_mirv {
        special_action = a;
    } else if let Some((_, a)) = best_hydro {
        special_action = a;
    } else if let Some((_, a)) = best_betray {
        special_action = a;
    } else if let Some((_, a)) = best_atom {
        special_action = a;
    } else if let Some((_, a)) = best_ally {
        special_action = a;
    }

    // --- 2. Economy Head (RELENTLESS SCALING: NO FLAT CEILINGS, COVERAGE-DRIVEN SAM DOME, MULTI-SILO H-BOMB ENGINE, WARSHIPS!) ---
    let mut econ_action = 0usize;
    let sam_cost = sim.unit_cost(pid, UnitType::SAMLauncher);

    // Reserve for SAM dome whenever uncovered value is threatened and gold >= 450k (don't stall tiny 125k builds early!)
    let save_for_sam = (need_sam_urgently || need_new_sam_site) && gold < sam_cost && gold >= 450_000;
    // Once SAM umbrella + core engine are online, save aggressively for 5M Hydrogen Bombs (and 35M MIRV when dominant)!
    let eco_roaring = cities >= 5
        && (factories + ports) >= 5
        && silos >= 1
        && sams >= 1
        && (covered_econ_frac >= 0.55 || sams >= max_desired_sams);
    let save_for_mirv = planning_mirv && obs.econ_mask[13];
    let save_for_hydro = !save_for_mirv && eco_roaring && gold >= 1_100_000 && gold < hydro_cost && obs.econ_mask[12];
    let desired_silos = (1 + (my_share * 10.0) as u32).clamp(1, 5);
    let desired_warships = if ports >= 1 && obs.global[55] > 0.5 {
        if hostile_nbr_count == 0 {
            ports.clamp(2, 5)
        } else {
            (ports / 2).clamp(1, 3)
        }
    } else {
        0
    };

    if need_sam_urgently && obs.econ_mask[9] {
        econ_action = 9;
    } else if save_for_mirv {
        econ_action = 13;
    } else if save_for_hydro {
        econ_action = 12;
    } else if need_new_sam_site && obs.econ_mask[9] {
        econ_action = 9;
    } else if need_sam_upgrade && obs.econ_mask[11] {
        econ_action = 11;
    } else if cities >= 3 && total_in > troops * 0.28 && dps < 3 && obs.econ_mask[7] && !save_for_sam {
        econ_action = 7;
    } else if !save_for_sam {
        // Dynamic hub stacking + expansion: NEVER stop building Cities/Factories/Ports/Silos/Warships!
        let city_act = if city_structs >= 2 && (sams >= 1 || city_structs >= 4) && obs.econ_mask[2] { 2 } else { 1 };
        let fac_act = if fac_structs >= 2 && (sams >= 1 || fac_structs >= 4) && obs.econ_mask[6] { 6 } else { 5 };
        let port_act = if port_structs >= 2 && (sams >= 1 || port_structs >= 4) && obs.econ_mask[4] { 4 } else { 3 };

        let mut best_eco: Option<(u64, usize)> = None;
        let consider = |best: &mut Option<(u64, usize)>, act: usize, ut: UnitType, weight: f64, mask: &[bool; NUM_ECON_ACTIONS]| {
            if mask[act] {
                let eff_cost = ((sim.unit_cost(pid, ut) as f64) / weight) as u64;
                if best.map_or(true, |(bc, _)| eff_cost < bc) {
                    *best = Some((eff_cost, act));
                }
            }
        };

        // City scales max_troops + regen forever; Factory scales rail gold forever; Port scales trade gold forever!
        let cw = if cities == 0 {
            5.0
        } else if cities < 4 {
            1.80
        } else if cities < 12 {
            1.35
        } else {
            1.05
        };
        consider(&mut best_eco, city_act, UnitType::City, cw, &obs.econ_mask);

        if cities >= 1 {
            let fw = if factories == 0 {
                3.2
            } else if factories < 4 {
                2.05
            } else if factories < 10 {
                1.55
            } else {
                1.15
            };
            consider(&mut best_eco, fac_act, UnitType::Factory, fw, &obs.econ_mask);

            let pw = if ports == 0 {
                2.6
            } else if ports < 4 {
                1.80
            } else if ports < 10 {
                1.35
            } else {
                1.00
            };
            consider(&mut best_eco, port_act, UnitType::Port, pw, &obs.econ_mask);
        }

        // Build Warships to protect amphibious invasions & raid enemy trade ships!
        if warships < desired_warships && cities >= 3 && obs.econ_mask[10] {
            let ww = if hostile_nbr_count == 0 { 1.90 } else { 1.25 };
            consider(&mut best_eco, 10, UnitType::Warship, ww, &obs.econ_mask);
        }

        if let Some((_, act)) = best_eco {
            econ_action = act;
        }
        // Prioritize Silo expansion early & continuously so we can launch rapid H-Bomb/MIRV salvos!
        if cities >= 3 && (ports + factories) >= 3 && silos < desired_silos && obs.econ_mask[8] {
            if silos == 0 || (cities >= 5 && (ports + factories) >= 5) {
                econ_action = 8;
            }
        }
    }

    // --- 3. Military & Ratio Head (Opening Tempo + Relentless Land Steamrolling + Coordinated Overseas Invasions!) ---
    let mut mil_action = 0usize;
    let mut ratio_action = 0usize;

    // A. Immediate counter-attack if getting hit (1-for-1 cancellation denies attacker 0.6x floor!)
    if total_in > troops * 0.12 && obs.mil_mask[51] {
        mil_action = 51;
        ratio_action = if total_in > troops * 0.35 {
            3 // 48%
        } else if total_in > troops * 0.20 {
            2 // 32%
        } else {
            1 // 20%
        };
    }
    // B. Retreat ONLY truly hopeless outnumbered PvP attacks (NEVER self-cancel our own winning 20% waves!)
    else if obs.mil_mask[50]
        && sim.attacks.iter().any(|a| {
            let qt = sim.players[a.target as usize].troops;
            a.active
                && a.attacker == pid
                && a.target != 0
                && !a.retreating
                && a.troops * 2.5 < qt
                && (troops + a.troops) * 1.15 < qt
        })
    {
        mil_action = 50;
    } else {
        // C. Budget-based Conquest Campaign (keeps 35-42% compound-interest peak regen early,
        //    then relentlessly multi-front steamrolls & invades overseas when dominant or hostNbr==0!)
        let mut best_bot: Option<(f64, usize, usize)> = None;
        let mut best_pvp: Option<(f64, usize, usize)> = None;
        let mut best_boat: Option<(f64, usize, usize)> = None;
        let dominant = my_share > 0.22;

        for slot in 0..MAX_ENTITIES {
            if !obs.entity_valid[slot] {
                continue;
            }
            let eid = obs.entity_ids[slot];
            let q = &sim.players[eid as usize];
            let my_out = outgoing.get(&eid).copied().unwrap_or(0.0);
            let eff_troops = troops + my_out;
            let ratio = eff_troops / q.troops.max(100.0);
            let enc = obs.entities[slot][17] as f64;
            let third_party = obs.entities[slot][16] as f64;
            let has_dp = obs.entities[slot][18] > 0.15;
            let post20_safe = obs.entities[slot][45] as f64; // (0.80*troops / other_hostile) / 3.0
            let post48_safe = obs.entities[slot][44] as f64;

            if obs.mil_mask[2 + slot] {
                if q.player_type == PlayerType::Bot {
                    let bot_gold_bonus = ((q.gold as f64) / 100_000.0).min(5.0);
                    let min_tr = if dominant || alive_non_bots <= 2 { 0.30 } else { 0.38 };
                    if my_out < q.troops * 1.25 && ratio > 1.40 && troop_ratio > min_tr {
                        let sc = 6.5 + ratio.ln() * 2.5 + enc * 4.5 + bot_gold_bonus * 1.5;
                        let r_idx = if ratio > 3.5 { 0 } else if ratio > 2.0 { 1 } else { 2 };
                        let act = if enc > 0.55 && enc < 0.88 && obs.mil_mask[1] && q.gold < 120_000 {
                            18 + slot
                        } else {
                            2 + slot
                        };
                        if best_bot.map_or(true, |(bs, _, _)| sc > bs) {
                            best_bot = Some((sc, act, r_idx));
                        }
                    }
                } else {
                    // Disciplined early compound-interest PvP -> Relentless mid/late conquest steamrolling!
                    let knockout = ratio > 2.3 && troops >= 25_000.0 && troop_ratio > 0.24;
                    let pressing_kill = my_out > q.troops * 0.55 && troop_ratio > 0.28;
                    let dominant_crush = dominant && ratio > 1.30 && troop_ratio > 0.32 && post20_safe > 0.22;
                    let strong_hammer = ratio > 1.42 && troop_ratio > 0.42 && post20_safe > 0.30;
                    let traitor_or_distracted = (q.is_traitor(sim.tick) || third_party > 0.25)
                        && ratio > 1.05
                        && troop_ratio > 0.36;
                    let overflow_push = troop_ratio > 0.56 && ratio > 0.90;
                    let max_out_cap = if dominant { troops * 1.45 } else { troops * 0.90 };

                    if (knockout || pressing_kill || dominant_crush || strong_hammer || traitor_or_distracted || overflow_push)
                        && my_out < max_out_cap
                        && (!has_dp || ratio > 1.75 || (overflow_push && ratio > 1.25) || knockout || dominant || q.is_traitor(sim.tick) || third_party > 0.30)
                    {
                        let mut sc = ratio.ln() * 4.2 + enc * 4.5 + third_party.min(2.5) * 4.5;
                        if q.is_traitor(sim.tick) {
                            sc += 7.0;
                        }
                        if knockout || pressing_kill {
                            sc += 7.0;
                        }
                        if dominant_crush {
                            sc += 3.0;
                        }
                        if has_dp {
                            sc -= 2.0;
                        }
                        let r_idx = if (knockout || ratio > 2.5 || q.is_traitor(sim.tick)) && post48_safe > 0.24 {
                            if troop_ratio > 0.42 { 3 } else { 2 } // 48% or 32%
                        } else if troop_ratio > 0.48 || (dominant && ratio > 1.6) {
                            2 // 32%
                        } else {
                            1 // 20%
                        };
                        if best_pvp.map_or(true, |(bs, _, _)| sc > bs) {
                            best_pvp = Some((sc, 2 + slot, r_idx));
                        }
                    }
                }
            }
            // Coordinated Overseas Amphibious Campaign:
            // When our continent is clear (`hostile_nbr_count == 0`), launch DECISIVE 32-48% invasions
            // (NOT puny 20% raids!) at troop_ratio > 0.32 so beachheads stick and conquer new continents!
            if obs.mil_mask[34 + slot] {
                let continent_clear = hostile_nbr_count == 0;
                let boat_ok = if continent_clear {
                    (troop_ratio > 0.32 && ratio > 0.85) || troop_ratio > 0.46
                } else {
                    troop_ratio > 0.48 && ratio > 1.50
                };
                if boat_ok {
                    let q_share_f = obs.entities[slot][10] as f64;
                    let dist_f = obs.entities[slot][25] as f64;
                    let sc = ratio.clamp(0.25, 10.0).ln() * 3.5
                        + q_share_f * 8.0
                        - dist_f * 3.0
                        + if q.player_type == PlayerType::Bot { 3.5 } else { 2.5 };
                    let r_idx = if continent_clear {
                        if troop_ratio > 0.42 && ratio < 4.0 {
                            3 // 48% massive amphibious hammer!
                        } else if troop_ratio > 0.34 {
                            2 // 32% strong reinforcing wave!
                        } else {
                            1 // 20%
                        }
                    } else if troop_ratio > 0.56 {
                        2
                    } else {
                        1
                    };
                    if best_boat.map_or(true, |(bs, _, _)| sc > bs) {
                        best_boat = Some((sc, 34 + slot, r_idx));
                    }
                }
            }
        }

        // D. Real-Engine Opening Tempo + Peak-Interest Terra Nullius Engine:
        // Match real Hard/Impossible Nations' tick-0 `troops/2` burst (`48%`) when unbordered so we
        // saturate `TERRA_NULLIUS_MIN_COST=5` max expansion speed and snowball border length O(t^2)
        // to 3.5%+ land by t=220 instead of getting boxed in!
        let tn_active = outgoing.get(&0).copied().unwrap_or(0.0);
        let tn_border_frac = obs.global[57];
        let ticks_since_start = sim.tick.saturating_sub(sim.start_tick);
        let tick0_burst = ticks_since_start < 16 && tn_active < 1_000.0 && hostile_nbr_count == 0 && total_in < 1.0;
        let unbordered_early = ticks_since_start < 260 && hostile_nbr_count == 0 && total_in < 1.0;

        // Compound-interest optimal TN expansion:
        // 1) Fire ONE tick-0 48% burst (exact Nation `troops / 2` parity!) to ignite perimeter O(t^2) growth.
        // 2) Immediately let home troops compound toward the 35-42% peak-growth sweet spot (NEVER drain to 4%!),
        //    sending crisp 20-32% follow-up waves whenever tr > 0.34 (unbordered) or tr > 0.38 (bordered).
        let tn_floor = if unbordered_early { 0.24 } else { 0.36 };
        let tn_min_stack = (troops * 0.38).max(18_000.0);
        let tn_boat_floor = if hostile_nbr_count == 0 { 0.36 } else { 0.48 };
        let want_tn = obs.mil_mask[1]
            && (tick0_burst
                || (!obs.tn_needs_boat && troop_ratio > tn_floor && tn_active < tn_min_stack)
                || (obs.tn_needs_boat && troop_ratio > tn_boat_floor));

        if tick0_burst && !obs.tn_needs_boat && obs.mil_mask[1] {
            mil_action = 1;
            ratio_action = 3; // Exact 48% tick-0 opening burst!
        } else if unbordered_early && want_tn && !obs.tn_needs_boat {
            mil_action = 1;
            ratio_action = if troop_ratio > 0.38 {
                2 // 32% -> lands right back in 26-34% peak regen!
            } else {
                1 // 20% -> keeps home troops safely compounding!
            };
        } else {
            if let Some((sc, a, r)) = best_pvp {
                if sc > 8.5 || !want_tn || tn_border_frac < 0.15 {
                    mil_action = a;
                    ratio_action = r;
                }
            }
            if mil_action == 0 && want_tn && !obs.tn_needs_boat && (tn_border_frac > 0.14 || troop_ratio < 0.48) {
                mil_action = 1;
                ratio_action = if troop_ratio > 0.46 {
                    3 // 48% strong continuous wave!
                } else if troop_ratio > 0.34 {
                    2 // 32% sustained wave!
                } else {
                    1 // 20% wave!
                };
            } else if mil_action == 0 {
                if let Some((_, a, r)) = best_pvp.or(best_bot).or(best_boat) {
                    mil_action = a;
                    ratio_action = r;
                } else if want_tn {
                    mil_action = 1;
                    ratio_action = if obs.tn_needs_boat { 2 } else { 1 };
                }
            }
        }
    }

    if !obs.econ_mask[econ_action] {
        econ_action = obs.econ_mask.iter().position(|&m| m).unwrap_or(0);
    }
    if !obs.special_mask[special_action] {
        special_action = obs.special_mask.iter().position(|&m| m).unwrap_or(0);
    }
    if !obs.mil_mask[mil_action] {
        mil_action = obs.mil_mask.iter().position(|&m| m).unwrap_or(0);
    }
    let cond_rm = crate::features::ratio_mask_for_mil(mil_action, troops, obs.tn_needs_boat);
    if !cond_rm[ratio_action.min(NUM_RATIO_ACTIONS - 1)] {
        ratio_action = cond_rm
            .iter()
            .enumerate()
            .find_map(|(i, &ok)| if ok && i >= ratio_action { Some(i) } else { None })
            .or_else(|| cond_rm.iter().rposition(|&ok| ok))
            .unwrap_or(NUM_RATIO_ACTIONS - 1);
    }

    StrategyDecision {
        mil_action,
        ratio_action,
        econ_action,
        special_action,
        value: 0.0,
    }
}
