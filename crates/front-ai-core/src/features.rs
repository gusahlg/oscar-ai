use front_sim::{rules, GameSim, PlayerId, PlayerType, Ruleset, TerrainType, UnitType};
use std::collections::HashSet;

pub const GLOBAL_DIM: usize = 64;
pub const MAX_ENTITIES: usize = 16;
pub const ENTITY_DIM: usize = 32;
pub const MAP_CH: usize = 8;
pub const MAP_GRID: usize = 16;

// Action head cardinalities
pub const NUM_MIL_ACTIONS: usize = 2 + MAX_ENTITIES * 3 + 2; // 52
pub const NUM_RATIO_ACTIONS: usize = 5; // 15%, 25%, 35%, 50%, 70%
pub const NUM_ECON_ACTIONS: usize = 11;
pub const NUM_SPECIAL_ACTIONS: usize = 1 + MAX_ENTITIES * 5; // 81

pub const RATIO_BUCKETS: [f64; NUM_RATIO_ACTIONS] = [0.10, 0.20, 0.32, 0.48, 0.70];

#[derive(Debug, Clone)]
pub struct StrategyObs {
    pub global: [f32; GLOBAL_DIM],
    pub entities: [[f32; ENTITY_DIM]; MAX_ENTITIES],
    pub entity_ids: [PlayerId; MAX_ENTITIES],
    pub entity_valid: [bool; MAX_ENTITIES],
    /// `[8, 16, 16]` spatial map summary
    pub map_grid: Vec<f32>,
    pub mil_mask: [bool; NUM_MIL_ACTIONS],
    pub ratio_mask: [bool; NUM_RATIO_ACTIONS],
    pub econ_mask: [bool; NUM_ECON_ACTIONS],
    pub special_mask: [bool; NUM_SPECIAL_ACTIONS],
}

/// Extract resolution-invariant dual-stream + entity-attention observation AND exact legality masks.
pub fn extract_strategy_obs(sim: &GameSim, pid: PlayerId) -> StrategyObs {
    let p = &sim.players[pid as usize];
    let non_fallout = sim.non_fallout_land().max(1) as f64;
    let win_frac = (sim.config.win_threshold_tenths as f64) / 1000.0;
    let max_t = sim.max_troops(pid).max(1.0);
    let troops = p.troops;
    let troop_ratio = troops / max_t;
    let regen = rules::troop_increase_rate(sim.config.ruleset, sim.config.difficulty, p, max_t);
    let land_share = (p.num_tiles_owned as f64) / non_fallout;
    let tile_weight = 1.0 / sim.map.area_scale;
    let virtual_tiles = (p.num_tiles_owned as f64) * tile_weight;

    let nbrs = sim.border_neighbors(pid);
    let incoming = sim.incoming_attacks_map(pid);
    let outgoing = sim.outgoing_attacks_map(pid);
    let total_in: f64 = incoming.values().sum();
    let total_out: f64 = outgoing.values().sum();

    let mut alive_non_bots: Vec<(PlayerId, u32)> = sim
        .players
        .iter()
        .skip(1)
        .filter(|q| q.alive && q.player_type != PlayerType::Bot)
        .map(|q| (q.id, q.num_tiles_owned))
        .collect();
    alive_non_bots.sort_by(|a, b| b.1.cmp(&a.1));
    let rank1_id = alive_non_bots.first().map(|x| x.0).unwrap_or(0);
    let rank1_tiles = alive_non_bots.first().map(|x| x.1).unwrap_or(1) as f64;
    let rank2_tiles = alive_non_bots.get(1).map(|x| x.1).unwrap_or(1) as f64;
    let my_rank = alive_non_bots
        .iter()
        .position(|&(id, _)| id == pid)
        .unwrap_or(alive_non_bots.len()) as f64;
    let alive_bots = sim
        .players
        .iter()
        .skip(1)
        .filter(|q| q.alive && q.player_type == PlayerType::Bot)
        .count();

    let incoming_reqs: HashSet<PlayerId> = sim
        .alliance_requests
        .iter()
        .filter(|r| r.to == pid)
        .map(|r| r.from)
        .collect();
    let active_allies = sim.alliances.iter().filter(|a| a.a == pid || a.b == pid).count();

    let ready_silos = sim
        .structures
        .iter()
        .filter(|s| {
            s.is_ready()
                && s.owner == pid
                && s.unit_type == UnitType::MissileSilo
                && s.cooldown_queue.len() < s.level as usize
        })
        .count();
    let total_my_structs = sim.structures.iter().filter(|s| s.alive && s.owner == pid).count();
    let my_sams: Vec<(u32, i64)> = sim
        .structures
        .iter()
        .filter(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::SAMLauncher)
        .map(|s| {
            let r = sim.map.scaled_radius(rules::sam_range_full(sim.config.ruleset, s.level));
            (s.tile, (r * r) as i64)
        })
        .collect();
    let covered_structs = sim
        .structures
        .iter()
        .filter(|s| {
            s.alive
                && s.owner == pid
                && s.unit_type != UnitType::SAMLauncher
                && my_sams.iter().any(|&(st, r2)| sim.map.dist_sq(st, s.tile) <= r2)
        })
        .count();

    let active_boats = sim.boats.iter().filter(|b| b.alive && b.owner == pid).count();
    let has_shore = sim.map.shore_tiles.iter().any(|&sh| sim.owner(sh) == pid);
    let has_port_shore = if sim.config.ruleset == Ruleset::FrontWars {
        sim.map
            .shore_tiles
            .iter()
            .any(|&sh| sim.owner(sh) == pid && sim.map.is_ocean_shore(sh))
    } else {
        has_shore
    };
    let my_wcomps: HashSet<u16> = if has_shore {
        sim.map
            .shore_tiles
            .iter()
            .filter(|&&sh| sim.owner(sh) == pid)
            .map(|&sh| sim.map.adjacent_water_comp(sh))
            .filter(|&c| c != 0)
            .collect()
    } else {
        HashSet::new()
    };

    // Border breakdown
    let total_border_sum: u32 = nbrs.values().sum::<u32>().max(1);
    let tn_border = nbrs.get(&0).copied().unwrap_or(0) as f64 / total_border_sum as f64;
    let mut bot_border = 0u32;
    let mut human_border = 0u32;
    for (&nid, &cnt) in &nbrs {
        if nid == 0 {
            continue;
        }
        if sim.players[nid as usize].player_type == PlayerType::Bot {
            bot_border += cnt;
        } else {
            human_border += cnt;
        }
    }

    // Build global feature vector (64 floats)
    let mut g = [0.0f32; GLOBAL_DIM];
    g[0] = land_share as f32;
    g[1] = (land_share / win_frac.max(0.1)).min(1.5) as f32;
    g[2] = ((virtual_tiles + 1.0).ln() / 14.0) as f32;
    g[3] = troop_ratio as f32;
    g[4] = (troop_ratio - 0.422) as f32; // signed offset from peak growth sweet spot!
    g[5] = ((regen / max_t) * 100.0) as f32;
    g[6] = ((troops + 1.0).ln() / 16.0) as f32;
    g[7] = ((max_t + 1.0).ln() / 16.0) as f32;
    g[8] = (((p.gold as f64) + 1.0).ln() / 18.0) as f32;
    g[9] = (((p.total_gold_earned as f64) / (sim.tick.max(1) as f64) + 1.0).ln() / 12.0) as f32;

    g[10] = (p.owned_count(UnitType::City) as f32) / 10.0;
    g[11] = (p.owned_count(UnitType::Port) as f32) / 8.0;
    g[12] = (p.owned_count(UnitType::Factory) as f32) / 8.0;
    g[13] = (p.owned_count(UnitType::DefensePost) as f32) / 8.0;
    g[14] = (p.owned_count(UnitType::MissileSilo) as f32) / 5.0;
    g[15] = (p.owned_count(UnitType::SAMLauncher) as f32) / 5.0;
    g[16] = (p.owned_count(UnitType::Warship) as f32) / 5.0;
    g[17] = (active_boats as f32) / 3.0;
    g[18] = (ready_silos as f32) / 5.0;

    let cost_units = [
        UnitType::City,
        UnitType::Port,
        UnitType::Factory,
        UnitType::DefensePost,
        UnitType::MissileSilo,
        UnitType::SAMLauncher,
        UnitType::Warship,
        UnitType::AtomBomb,
        UnitType::HydrogenBomb,
        UnitType::MIRV,
    ];
    for (ci, &ut) in cost_units.iter().enumerate() {
        let c = sim.unit_cost(pid, ut).max(1) as f64;
        let ratio = ((p.gold as f64) / c).min(4.0) as f32;
        g[19 + ci] = ratio;
        g[29 + ci] = if p.gold >= sim.unit_cost(pid, ut) { 1.0 } else { 0.0 };
    }

    g[39] = (total_in / troops.max(100.0)).min(4.0) as f32;
    g[40] = (total_out / troops.max(100.0)).min(4.0) as f32;
    g[41] = (sim.attacks.iter().filter(|a| a.active && a.attacker == pid).count() as f32) / 5.0;
    g[42] = if p.is_traitor(sim.tick) { 1.0 } else { 0.0 };
    g[43] = if p.is_traitor(sim.tick) {
        ((p.traitor_until - sim.tick) as f32) / 300.0
    } else {
        0.0
    };
    g[44] = if sim.tick < sim.start_tick + rules::SPAWN_IMMUNITY_TICKS { 1.0 } else { 0.0 };
    g[45] = (sim.tick as f32) / (sim.config.max_ticks.max(1) as f32);
    g[46] = (my_rank / (alive_non_bots.len().max(1) as f64)) as f32;
    g[47] = ((p.num_tiles_owned as f64 - rank1_tiles) / non_fallout) as f32;
    g[48] = ((p.num_tiles_owned as f64 - rank2_tiles) / non_fallout) as f32;
    g[49] = (alive_non_bots.len() as f32) / 16.0;
    g[50] = (alive_bots as f32) / 24.0;
    g[51] = (active_allies as f32) / 3.0;
    g[52] = (incoming_reqs.len() as f32) / 3.0;
    g[53] = if sim.config.ruleset == Ruleset::FrontWars { 1.0 } else { 0.0 };
    g[54] = win_frac as f32;
    g[55] = if has_shore { 1.0 } else { 0.0 };
    g[56] = ((p.border_tiles.len() as f64) / sim.map.linear_scale / 500.0).min(3.0) as f32;
    g[57] = tn_border as f32;
    g[58] = (bot_border as f32) / (total_border_sum as f32);
    g[59] = (human_border as f32) / (total_border_sum as f32);
    g[60] = if total_my_structs > 0 {
        (covered_structs as f32) / (total_my_structs as f32)
    } else {
        0.0
    };
    let other_ports_count = sim
        .structures
        .iter()
        .filter(|s| s.is_ready() && s.owner != pid && s.unit_type == UnitType::Port && sim.can_trade(pid, s.owner))
        .count();
    g[61] = (sim.mirvs_launched as f32) / 5.0;
    g[62] = (other_ports_count as f32 / 8.0).min(2.0);
    g[63] = (sim.num_fallout_tiles as f32) / (sim.map.num_land_tiles.max(1) as f32);

    // =========================================================================
    // Select Top-16 Entities with GUARANTEED inclusion of incoming threats & alliance requests!
    // =========================================================================
    let (my_cx, my_cy) = p.centroid();
    let map_diag = ((sim.map.width as f64).powi(2) + (sim.map.height as f64).powi(2)).sqrt().max(1.0);

    let mut scored_entities: Vec<(f64, PlayerId)> = Vec::new();
    for q in sim.players.iter().skip(1) {
        if !q.alive || q.id == pid {
            continue;
        }
        let mut prio = 0.0;
        // Tier 1 guarantee: actively attacking us
        if let Some(&inc) = incoming.get(&q.id) {
            prio += 1000.0 + inc / troops.max(100.0) * 100.0;
        }
        // Tier 2 guarantee: sent us an alliance request
        if incoming_reqs.contains(&q.id) {
            prio += 800.0;
        }
        // Tier 3: directly bordering
        if let Some(&sb) = nbrs.get(&q.id) {
            prio += 400.0 + (sb as f64).ln_1p() * 15.0;
            if q.player_type != PlayerType::Bot {
                prio += 80.0;
            }
            if q.is_traitor(sim.tick) {
                prio += 120.0;
            }
        }
        // Tier 4: active allies
        if sim.is_allied(pid, q.id) {
            prio += 350.0;
        }
        // Tier 5: global power / leader relevance
        let q_share = (q.num_tiles_owned as f64) / non_fallout;
        prio += q_share * 300.0;
        if q.id == rank1_id {
            prio += 200.0;
        }
        let (qx, qy) = q.centroid();
        let dist = ((qx - my_cx).powi(2) + (qy - my_cy).powi(2)).sqrt() / map_diag;
        prio -= dist * 40.0;
        scored_entities.push((prio, q.id));
    }
    scored_entities.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut entities = [[0.0f32; ENTITY_DIM]; MAX_ENTITIES];
    let mut entity_ids = [0u16; MAX_ENTITIES];
    let mut entity_valid = [false; MAX_ENTITIES];

    for (slot, &(_, eid)) in scored_entities.iter().take(MAX_ENTITIES).enumerate() {
        let q = &sim.players[eid as usize];
        entity_ids[slot] = eid;
        entity_valid[slot] = true;

        let shared_b = nbrs.get(&eid).copied().unwrap_or(0);
        let inc_t = incoming.get(&eid).copied().unwrap_or(0.0);
        let out_t = outgoing.get(&eid).copied().unwrap_or(0.0);
        let third_party_in: f64 = sim
            .attacks
            .iter()
            .filter(|a| a.active && a.target == eid && a.attacker != pid)
            .map(|a| a.troops)
            .sum();
        let enc_frac = if shared_b > 0 {
            sim.encirclement_fraction(pid, eid)
        } else {
            0.0
        };

        let q_dps = sim
            .structures
            .iter()
            .filter(|s| s.is_ready() && s.owner == eid && s.unit_type == UnitType::DefensePost)
            .count();
        let q_cities = q.owned_count(UnitType::City);
        let q_econ = q.owned_count(UnitType::Port) + q.owned_count(UnitType::Factory);
        let q_silos = q.owned_count(UnitType::MissileSilo);
        let q_sams = q.owned_count(UnitType::SAMLauncher);

        let coastal_reach = if has_shore && active_boats < rules::MAX_BOATS {
            sim.map.shore_tiles.iter().step_by(4).any(|&sh| {
                sim.owner(sh) == eid && my_wcomps.contains(&sim.map.adjacent_water_comp(sh))
            })
        } else {
            false
        };

        let (qx, qy) = q.centroid();
        let dist = ((qx - my_cx).powi(2) + (qy - my_cy).powi(2)).sqrt() / map_diag;
        let q_v_tiles = (q.num_tiles_owned.max(1) as f64) * tile_weight;
        let q_density = q.troops / q_v_tiles;

        let e = &mut entities[slot];
        e[0] = 1.0;
        e[1] = if q.player_type == PlayerType::Bot { 1.0 } else { 0.0 };
        e[2] = if q.player_type == PlayerType::Nation { 1.0 } else { 0.0 };
        e[3] = if q.player_type == PlayerType::Human { 1.0 } else { 0.0 };
        e[4] = if shared_b > 0 { 1.0 } else { 0.0 };
        e[5] = if sim.is_allied(pid, eid) { 1.0 } else { 0.0 };
        e[6] = if incoming_reqs.contains(&eid) { 1.0 } else { 0.0 };
        e[7] = if q.is_traitor(sim.tick) { 1.0 } else { 0.0 };
        e[8] = (p.relation(eid) / 100.0) as f32;
        e[9] = (((q.num_tiles_owned as f64 + 1.0) / (p.num_tiles_owned as f64 + 1.0)).ln() / 4.0)
            .clamp(-2.0, 2.0) as f32;
        e[10] = ((q.num_tiles_owned as f64) / non_fallout) as f32;
        e[11] = (((q.troops + 100.0) / (troops + 100.0)).ln() / 4.0).clamp(-2.0, 2.0) as f32;
        e[12] = ((q_density + 1.0).ln() / 10.0).min(2.0) as f32;
        e[13] = (shared_b as f32) / (total_border_sum as f32);
        e[14] = (inc_t / troops.max(100.0)).min(4.0) as f32;
        e[15] = (out_t / troops.max(100.0)).min(4.0) as f32;
        e[16] = (third_party_in / q.troops.max(100.0)).min(4.0) as f32;
        e[17] = enc_frac;
        e[18] = (q_dps as f32 / 5.0).min(1.5);
        e[19] = (q_cities as f32 / 10.0).min(2.0);
        e[20] = (q_econ as f32 / 10.0).min(2.0);
        e[21] = (q_silos as f32 / 4.0).min(2.0);
        e[22] = (q_sams as f32 / 4.0).min(2.0);
        e[23] = ((q_cities + q_silos * 2 + q_econ) as f32 / (q_sams as f32 + 1.0) / 10.0).min(2.0);
        e[24] = if coastal_reach { 1.0 } else { 0.0 };
        let sam_cd_dur = rules::sam_cooldown(sim.config.ruleset);
        let mut q_sams_on_cd = 0usize;
        let mut q_sams_ready_total = 0usize;
        for s in &sim.structures {
            if s.is_ready() && s.owner == eid && s.unit_type == UnitType::SAMLauncher {
                q_sams_ready_total += 1;
                let active_cd = s
                    .cooldown_queue
                    .iter()
                    .filter(|&&lt| sim.tick < lt + sam_cd_dur)
                    .count();
                if active_cd >= s.level as usize {
                    q_sams_on_cd += 1;
                }
            }
        }
        let sam_cd_frac = if q_sams_ready_total > 0 {
            (q_sams_on_cd as f32) / (q_sams_ready_total as f32)
        } else {
            0.0
        };
        let my_nuke_targeting = sim
            .nukes
            .iter()
            .any(|n| n.alive && n.owner == pid && sim.owner(n.dst_tile) == eid);

        e[25] = dist as f32;
        e[26] = (((q.gold as f64) + 1.0).ln() / 18.0) as f32;
        e[27] = if eid == rank1_id { 1.0 } else { 0.0 };
        e[28] = ((qx - my_cx) / (sim.map.width.max(1) as f64)) as f32;
        e[29] = ((qy - my_cy) / (sim.map.height.max(1) as f64)) as f32;
        e[30] = sam_cd_frac;
        e[31] = if my_nuke_targeting { 1.0 } else { 0.0 };
    }

    // =========================================================================
    // 8 x 16 x 16 Spatial Map Summary (fast strided aggregation)
    // =========================================================================
    let mg = MAP_GRID;
    let mgg = mg * mg;
    let mut map_grid = vec![0.0f32; MAP_CH * mgg];
    let mut cell_cnt = vec![0.0f32; mgg];
    let w = sim.map.width as usize;
    let h = sim.map.height as usize;
    let sx = (w / 64).max(1);
    let sy = (h / 64).max(1);

    for y in (0..h).step_by(sy) {
        let cy = ((y * mg) / h).min(mg - 1);
        for x in (0..w).step_by(sx) {
            let cx = ((x * mg) / w).min(mg - 1);
            let ci = cy * mg + cx;
            cell_cnt[ci] += 1.0;
            let tr = sim.map.tile_ref(x as u32, y as u32);
            if !sim.map.is_land(tr) {
                continue;
            }
            let ow = sim.owner(tr);
            if ow == pid {
                map_grid[0 * mgg + ci] += 1.0;
            } else if ow == 0 {
                map_grid[2 * mgg + ci] += 1.0;
            } else if sim.players[ow as usize].player_type == PlayerType::Bot {
                map_grid[3 * mgg + ci] += 1.0;
            } else {
                map_grid[1 * mgg + ci] += 1.0;
            }
            if sim.map.terrain_type(tr) == TerrainType::Mountain {
                map_grid[4 * mgg + ci] += 1.0;
            }
        }
    }
    for ci in 0..mgg {
        let c = cell_cnt[ci].max(1.0);
        for ch in 0..5 {
            map_grid[ch * mgg + ci] /= c;
        }
    }
    // Ch 5: own structures, Ch 6: enemy structures
    for s in &sim.structures {
        if !s.alive {
            continue;
        }
        let (x, y) = sim.map.coords(s.tile);
        let cx = (((x as usize) * mg) / w).min(mg - 1);
        let cy = (((y as usize) * mg) / h).min(mg - 1);
        let ci = cy * mg + cx;
        let ch = if s.owner == pid { 5 } else { 6 };
        map_grid[ch * mgg + ci] = (map_grid[ch * mgg + ci] + 0.25).min(2.0);
    }
    // Ch 7: own border frontlines (contested borders!)
    let bstep = (p.border_tiles.len() / 128).max(1);
    for &bt in p.border_tiles.iter().step_by(bstep) {
        let (x, y) = sim.map.coords(bt);
        let cx = (((x as usize) * mg) / w).min(mg - 1);
        let cy = (((y as usize) * mg) / h).min(mg - 1);
        let ci = cy * mg + cx;
        map_grid[7 * mgg + ci] = (map_grid[7 * mgg + ci] + 0.15).min(1.5);
    }

    // =========================================================================
    // Exact Action Masks (coupled cleanly to game legality!)
    // =========================================================================
    let mut mil_mask = [false; NUM_MIL_ACTIONS];
    mil_mask[0] = true; // Hold is always legal
    let has_troops = troops >= 200.0;
    let has_tn_shore_boat = has_troops
        && !nbrs.contains_key(&0)
        && has_shore
        && active_boats < rules::MAX_BOATS
        && sim.map.shore_tiles.iter().step_by(4).any(|&sh| {
            sim.owner(sh) == 0 && my_wcomps.contains(&sim.map.adjacent_water_comp(sh))
        });
    if has_troops && (nbrs.contains_key(&0) || has_tn_shore_boat) {
        mil_mask[1] = true; // Expand Terra Nullius (land OR amphibious island-hop when landlocked!)
    }
    let in_spawn_imm = sim.tick < sim.start_tick + rules::SPAWN_IMMUNITY_TICKS;
    for slot in 0..MAX_ENTITIES {
        if !entity_valid[slot] {
            continue;
        }
        let eid = entity_ids[slot];
        let allied = sim.is_allied(pid, eid);
        let can_hit = has_troops && !in_spawn_imm && (!allied || sim.config.ruleset == Ruleset::FrontWars);
        if can_hit && nbrs.contains_key(&eid) {
            mil_mask[2 + slot] = true; // Land Attack
            mil_mask[2 + MAX_ENTITIES + slot] = true; // Encircle / Flank Attack
        }
        if can_hit && entities[slot][24] > 0.5 && active_boats < rules::MAX_BOATS {
            mil_mask[2 + MAX_ENTITIES * 2 + slot] = true; // Amphibious Boat Attack
        }
    }
    // Cancel attack legal if we have at least one active non-retreating PvP attack
    if sim
        .attacks
        .iter()
        .any(|a| a.active && a.attacker == pid && a.target != 0 && !a.retreating)
    {
        mil_mask[50] = true;
    }
    // Counter-attack legal if someone bordering us is actively attacking us
    if has_troops && incoming.keys().any(|&aid| nbrs.contains_key(&aid) && !sim.is_allied(pid, aid)) {
        mil_mask[51] = true;
    }

    let ratio_mask = [true; NUM_RATIO_ACTIONS];

    // Economy mask (exact placement/upgrade legality so policies NEVER deadlock on spacing or lake-shore!)
    let mut econ_mask = [false; NUM_ECON_ACTIONS];
    econ_mask[0] = true; // Save Gold always legal
    let gold = p.gold;
    let has_interior_spot = if gold >= 125_000 {
        front_sim::bots::find_best_interior_tile(sim, pid).is_some()
    } else {
        false
    };
    if gold >= sim.unit_cost(pid, UnitType::City) {
        let has_ready_city = sim.structures.iter().any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::City);
        if has_interior_spot || has_ready_city {
            econ_mask[1] = true;
        }
        if has_ready_city {
            econ_mask[2] = true;
        }
    }
    if gold >= sim.unit_cost(pid, UnitType::Port) {
        let has_ready_port = sim
            .structures
            .iter()
            .any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::Port);
        if has_port_shore && (front_sim::bots::find_best_port_tile(sim, pid).is_some() || has_ready_port) {
            econ_mask[3] = true;
        }
        if has_ready_port {
            econ_mask[4] = true;
        }
    }
    if gold >= sim.unit_cost(pid, UnitType::Factory) {
        let has_ready_fac = sim.structures.iter().any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::Factory);
        if has_interior_spot || has_ready_fac {
            econ_mask[5] = true;
        }
        if has_ready_fac {
            econ_mask[6] = true;
        }
    }
    if gold >= sim.unit_cost(pid, UnitType::DefensePost)
        && p.owned_count(UnitType::City) >= 2
        && p.owned_count(UnitType::DefensePost) < 4
        && !p.border_tiles.is_empty()
        && front_sim::bots::find_best_defense_post_tile(sim, pid).is_some()
    {
        econ_mask[7] = true;
    }
    if gold >= sim.unit_cost(pid, UnitType::MissileSilo) {
        let has_ready_silo = sim.structures.iter().any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::MissileSilo);
        if has_interior_spot || has_ready_silo {
            econ_mask[8] = true;
        }
    }
    if gold >= sim.unit_cost(pid, UnitType::SAMLauncher) {
        let has_ready_sam = sim.structures.iter().any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::SAMLauncher);
        if has_interior_spot || has_ready_sam {
            econ_mask[9] = true;
        }
    }
    if gold >= sim.unit_cost(pid, UnitType::Warship)
        && p.owned_count(UnitType::Warship) < 4
        && sim.structures.iter().any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::Port)
    {
        econ_mask[10] = true;
    }

    // Special mask (Nukes + Diplomacy)
    let mut special_mask = [false; NUM_SPECIAL_ACTIONS];
    special_mask[0] = true; // No-op always legal
    let can_atom = ready_silos > 0 && gold >= sim.unit_cost(pid, UnitType::AtomBomb);
    let can_hydro = ready_silos > 0 && gold >= sim.unit_cost(pid, UnitType::HydrogenBomb);
    let can_mirv = ready_silos > 0 && gold >= sim.unit_cost(pid, UnitType::MIRV);

    for slot in 0..MAX_ENTITIES {
        if !entity_valid[slot] {
            continue;
        }
        let eid = entity_ids[slot];
        let is_bot = sim.players[eid as usize].player_type == PlayerType::Bot;
        let allied = sim.is_allied(pid, eid);
        if !is_bot && !allied {
            if can_atom {
                special_mask[1 + slot] = true;
            }
            if can_hydro {
                special_mask[1 + MAX_ENTITIES + slot] = true;
            }
            if can_mirv {
                special_mask[1 + MAX_ENTITIES * 2 + slot] = true;
            }
        }
        if !sim.config.disable_alliances && !is_bot {
            if !allied && active_allies < 3 {
                let on_cd = p
                    .last_alliance_req_tick
                    .get(&eid)
                    .map_or(false, |&lt| sim.tick < lt + rules::ALLIANCE_REQ_COOLDOWN);
                if incoming_reqs.contains(&eid) || !on_cd {
                    special_mask[1 + MAX_ENTITIES * 3 + slot] = true;
                }
            }
            if allied {
                special_mask[1 + MAX_ENTITIES * 4 + slot] = true;
            }
        }
    }

    StrategyObs {
        global: g,
        entities,
        entity_ids,
        entity_valid,
        map_grid,
        mil_mask,
        ratio_mask,
        econ_mask,
        special_mask,
    }
}
