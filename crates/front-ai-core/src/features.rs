use front_sim::{rules, GameSim, PlayerId, PlayerType, Ruleset, TerrainType, UnitType};
use std::collections::{HashMap, HashSet};

pub const GLOBAL_DIM: usize = 112;
pub const MAX_ENTITIES: usize = 16;
pub const ENTITY_DIM: usize = 48;
pub const MAP_CH: usize = 12;
pub const MAP_GRID: usize = 16;
pub const V6_GLOBAL_DIM: usize = 80;
pub const V6_ENTITY_DIM: usize = 38;
pub const V6_MAP_CH: usize = 10;
pub const V5_GLOBAL_DIM: usize = 72;
pub const V5_ENTITY_DIM: usize = 32;
pub const V5_MAP_CH: usize = 8;

/// Map military action index (`0..52`) to coarse action kind (`0..7`) for Action-Conditioned Ratio Head:
/// 0=Hold, 1=ExpandTN, 2=LandAttack, 3=Encircle, 4=Boat, 5=Cancel, 6=Counter
#[inline]
pub fn mil_action_kind(mil_action: usize) -> usize {
    match mil_action {
        0 => 0,
        1 => 1,
        2..=17 => 2,
        18..=33 => 3,
        34..=49 => 4,
        50 => 5,
        _ => 6,
    }
}

/// Entity slot (`Some(0..16)`) targeted by a military action, or `None` for global actions.
#[inline]
pub fn mil_action_entity_slot(mil_action: usize) -> Option<usize> {
    if (2..2 + MAX_ENTITIES * 3).contains(&mil_action) {
        Some((mil_action - 2) % MAX_ENTITIES)
    } else {
        None
    }
}

/// Exact conditional ratio legality given selected military action and current troops.
/// Ensures Boat attacks only select ratios producing >= 300 troops (or fallback to largest bucket).
#[inline]
pub fn ratio_mask_for_mil(mil_action: usize, troops: f64, tn_needs_boat: bool) -> [bool; NUM_RATIO_ACTIONS] {
    let is_boat = (34..=49).contains(&mil_action) || (mil_action == 1 && tn_needs_boat);
    let min_send = if is_boat { 300.0 } else { 100.0 };
    if mil_action == 0 || mil_action == 50 {
        return [true; NUM_RATIO_ACTIONS];
    }
    let mut mask = [false; NUM_RATIO_ACTIONS];
    let mut any = false;
    for i in 0..NUM_RATIO_ACTIONS {
        if troops * RATIO_BUCKETS[i] >= min_send {
            mask[i] = true;
            any = true;
        }
    }
    if !any {
        mask[NUM_RATIO_ACTIONS - 1] = true;
    }
    mask
}

// Action head cardinalities
pub const NUM_MIL_ACTIONS: usize = 2 + MAX_ENTITIES * 3 + 2; // 52
pub const NUM_RATIO_ACTIONS: usize = 5; // 10%, 20%, 32%, 48%, 70%
/// Economy actions (15):
/// 0: SaveGold / KeepReserve
/// 1: BuildCity, 2: UpgradeCity
/// 3: BuildPort, 4: UpgradePort
/// 5: BuildFactory, 6: UpgradeFactory
/// 7: BuildDefensePost
/// 8: Build/Upgrade MissileSilo (or ReserveSilo if unaffordable & viable)
/// 9: Build NEW SAMLauncher (or ReserveSAM if unaffordable & viable)
/// 10: BuildWarship
/// 11: UpgradeSAM (multi-shot capacity vs nuke spam + OpenFront range boost)
/// 12: ReserveHydrogenBomb (persistent savings intent for 5M H-Bomb)
/// 13: ReserveMIRV (persistent savings intent for MIRV)
/// 14: CancelReserve (abort active savings intent)
pub const NUM_ECON_ACTIONS: usize = 15;
pub const NUM_SPECIAL_ACTIONS: usize = 1 + MAX_ENTITIES * 5; // 81

pub const RATIO_BUCKETS: [f64; NUM_RATIO_ACTIONS] = [0.10, 0.20, 0.32, 0.48, 0.70];

/// Persistent policy-selected resource savings intent.
/// Allows PPO to choose SAMs (1.5M), Silos (1.0M), H-Bombs (5M), and MIRVs (35M) in a single
/// decision without needing 15+ consecutive random SaveGold rolls across the 1.0M City/Port/Factory cap!
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReserveGoal {
    #[default]
    None,
    SAM,
    Silo,
    Hydro,
    MIRV,
}

pub const HIST_LEN: usize = 12;

/// Player-ID-keyed temporal combat & momentum memory (immune to Top-16 slot permutation!).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerHistEntry {
    pub tiles_ema: f32,
    pub troops_ema: f32,
    pub last_attacked_by_me_tick: u32,
    pub target_tiles_at_my_attack: f32,
    pub last_attacked_me_tick: u32,
    pub last_seen_tick: u32,
}

/// Per-agent runtime controller state (identical across training, league self-play, eval, and live client!).
#[derive(Debug, Clone, Default)]
pub struct AgentRuntimeState {
    pub reserve_goal: ReserveGoal,
    pub reserve_start_tick: u32,
    pub reserve_decisions_held: u16,
    pub reserve_ready_ticks: u8,
    pub prev_gold_earned: u64,
    pub prev_gold_tick: u32,
    pub recent_gold_per_tick: f32,
    // v7 Temporal & Commitment-Risk Memory (keyed by decision ring & PlayerId!)
    pub hist_cursor: usize,
    pub hist_count: usize,
    pub own_tiles_hist: [f32; HIST_LEN],
    pub own_tr_hist: [f32; HIST_LEN],
    pub commit_hist: [f32; HIST_LEN],
    pub pending_commit_troops: f32,
    pub last_attack_tick: u32,
    pub last_counter_punch_tick: u32,
    pub prev_incoming_count: u16,
    pub land_eff_ema: f32,
    pub last_hist_tick: u32,
    pub player_hist: HashMap<PlayerId, PlayerHistEntry>,
    // Episode telemetry counters
    pub reserves_started: u32,
    pub reserves_completed: u32,
    pub reserves_cancelled: u32,
    pub factories_built: u32,
    pub sams_built: u32,
    pub silos_built: u32,
    pub atoms_fired: u32,
    pub hydro_fired: u32,
    pub mirv_fired: u32,
}

impl AgentRuntimeState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Record an outgoing offensive troop commitment (called identically in training, eval, and live client!).
    pub fn record_offensive_commit(
        &mut self,
        target_id: PlayerId,
        sent_troops: f64,
        target_tiles: u32,
        tick: u32,
    ) {
        self.pending_commit_troops += sent_troops as f32;
        self.last_attack_tick = tick;
        if target_id != 0 {
            let e = self.player_hist.entry(target_id).or_default();
            if tick >= e.last_attacked_by_me_tick.saturating_add(24) || e.target_tiles_at_my_attack <= 0.0 {
                e.target_tiles_at_my_attack = target_tiles as f32;
            }
            e.last_attacked_by_me_tick = tick;
        }
    }

    /// Idempotent per-tick refresh of recent gold income EMA, combat memory ring, and invalid/expired reserve cleanup.
    pub fn refresh_before_obs(&mut self, sim: &GameSim, pid: PlayerId) {
        let p = &sim.players[pid as usize];
        if !p.alive {
            self.reserve_goal = ReserveGoal::None;
            return;
        }
        if sim.tick > self.prev_gold_tick {
            let dt = (sim.tick - self.prev_gold_tick) as f32;
            let dg = p.total_gold_earned.saturating_sub(self.prev_gold_earned) as f32;
            let inst_rate = dg / dt.max(1.0);
            if self.prev_gold_tick == 0 {
                self.recent_gold_per_tick = inst_rate;
            } else {
                // Fast EMA (~40 ticks window) so recent nuke losses or trade booms reflect immediately!
                let alpha = (dt / 40.0).clamp(0.05, 0.65);
                self.recent_gold_per_tick =
                    (1.0 - alpha) * self.recent_gold_per_tick + alpha * inst_rate;
            }
            self.prev_gold_earned = p.total_gold_earned;
            self.prev_gold_tick = sim.tick;
        }

        // Update temporal history ring & per-player EMAs once per new tick
        if sim.tick > self.last_hist_tick {
            let max_t = sim.max_troops(pid).max(1.0) as f32;
            let cur_tiles = p.num_tiles_owned as f32;
            let cur_tr = (p.troops as f32 / max_t).clamp(0.0, 1.5);
            let committed_now = self.pending_commit_troops;
            self.pending_commit_troops = 0.0;

            if self.hist_count > 0 {
                let prev_idx = (self.hist_cursor + HIST_LEN - 1) % HIST_LEN;
                let prev_tiles = self.own_tiles_hist[prev_idx];
                let prev_commit = self.commit_hist[prev_idx];
                if prev_commit > 500.0 {
                    let eff = ((cur_tiles - prev_tiles) / (prev_commit / 10_000.0).max(0.1)).clamp(-2.0, 2.0) / 2.0;
                    self.land_eff_ema = 0.75 * self.land_eff_ema + 0.25 * eff;
                }
            }

            let slot = self.hist_cursor;
            self.own_tiles_hist[slot] = cur_tiles;
            self.own_tr_hist[slot] = cur_tr;
            self.commit_hist[slot] = committed_now;
            self.hist_cursor = (slot + 1) % HIST_LEN;
            self.hist_count = (self.hist_count + 1).min(HIST_LEN);

            let inc_cnt = sim
                .attacks
                .iter()
                .filter(|a| a.active && a.target == pid && a.attacker != 0)
                .count() as u16;
            if inc_cnt > self.prev_incoming_count
                && self.last_attack_tick > 0
                && sim.tick <= self.last_attack_tick.saturating_add(40)
            {
                self.last_counter_punch_tick = sim.tick;
            }
            self.prev_incoming_count = inc_cnt;

            // Update per-player combat & momentum history keyed by PlayerId
            for a in &sim.attacks {
                if a.active && a.target == pid && a.attacker != 0 {
                    self.player_hist.entry(a.attacker).or_default().last_attacked_me_tick = sim.tick;
                }
            }
            for q in sim.players.iter().skip(1) {
                if !q.alive || q.id == pid || q.player_type == PlayerType::Bot {
                    continue;
                }
                let e = self.player_hist.entry(q.id).or_default();
                let qt = q.num_tiles_owned as f32;
                let qtr = q.troops as f32;
                if e.last_seen_tick == 0 {
                    e.tiles_ema = qt;
                    e.troops_ema = qtr;
                } else {
                    e.tiles_ema = 0.80 * e.tiles_ema + 0.20 * qt;
                    e.troops_ema = 0.80 * e.troops_ema + 0.20 * qtr;
                }
                e.last_seen_tick = sim.tick;
            }
            self.last_hist_tick = sim.tick;
        }

        if self.reserve_goal != ReserveGoal::None {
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
            let cities = p.owned_count(UnitType::City);
            let silos = p.owned_count(UnitType::MissileSilo);
            let sams = p.owned_count(UnitType::SAMLauncher);

            let prereq_ok = match self.reserve_goal {
                ReserveGoal::None => true,
                ReserveGoal::SAM => cities >= 2 && sams < 24,
                ReserveGoal::Silo => cities >= 2 && silos < 12,
                // Check live Silo ownership (NOT ready_silos > 0!) so a brief 75t cooldown never aborts H-Bomb/MIRV saving!
                ReserveGoal::Hydro => silos > 0,
                ReserveGoal::MIRV => silos > 0 && cities >= 5,
            };

            let max_hold: u16 = match self.reserve_goal {
                ReserveGoal::MIRV => 360,
                ReserveGoal::Hydro => 220,
                _ => 120,
            };

            let expired = !prereq_ok
                || self.reserve_decisions_held >= max_hold
                || (self.reserve_ready_ticks >= 4 && ready_silos > 0)
                || self.reserve_ready_ticks >= 25;

            if expired {
                self.reserve_goal = ReserveGoal::None;
                self.reserve_decisions_held = 0;
                self.reserve_ready_ticks = 0;
                self.reserves_cancelled += 1;
            }
        }
    }

    pub fn target_cost(&self, sim: &GameSim, pid: PlayerId) -> u64 {
        match self.reserve_goal {
            ReserveGoal::None => 0,
            ReserveGoal::SAM => sim.unit_cost(pid, UnitType::SAMLauncher),
            ReserveGoal::Silo => sim.unit_cost(pid, UnitType::MissileSilo),
            ReserveGoal::Hydro => sim.unit_cost(pid, UnitType::HydrogenBomb),
            ReserveGoal::MIRV => sim.unit_cost(pid, UnitType::MIRV),
        }
    }

    pub fn start_reserve(&mut self, goal: ReserveGoal, tick: u32) {
        self.reserve_goal = goal;
        self.reserve_start_tick = tick;
        self.reserve_decisions_held = 0;
        self.reserve_ready_ticks = 0;
        self.reserves_started += 1;
    }

    pub fn complete_reserve(&mut self) {
        if self.reserve_goal != ReserveGoal::None {
            self.reserve_goal = ReserveGoal::None;
            self.reserve_decisions_held = 0;
            self.reserve_ready_ticks = 0;
            self.reserves_completed += 1;
        }
    }

    pub fn cancel_reserve(&mut self) {
        if self.reserve_goal != ReserveGoal::None {
            self.reserve_goal = ReserveGoal::None;
            self.reserve_decisions_held = 0;
            self.reserve_ready_ticks = 0;
            self.reserves_cancelled += 1;
        }
    }
}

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
    /// Current troop count & TN-boat flag for exact conditional ratio legality `ratio_mask_for_mil`
    pub troops: f64,
    pub tn_needs_boat: bool,
}

/// Stateless compatibility wrapper (uses default empty runtime state).
pub fn extract_strategy_obs(sim: &GameSim, pid: PlayerId) -> StrategyObs {
    let mut dummy = AgentRuntimeState::default();
    extract_strategy_obs_with_state(sim, pid, &mut dummy)
}

/// Extract resolution-invariant dual-stream + entity-attention observation AND exact legality masks
/// coupled with `AgentRuntimeState` (persistent savings intent + recent income + nuclear readiness).
pub fn extract_strategy_obs_with_state(
    sim: &GameSim,
    pid: PlayerId,
    state: &mut AgentRuntimeState,
) -> StrategyObs {
    state.refresh_before_obs(sim, pid);

    let p = &sim.players[pid as usize];
    let non_fallout = sim.non_fallout_land().max(1) as f64;
    let win_frac = (sim.config.win_threshold_tenths as f64) / 1000.0;
    let max_t = sim.max_troops(pid).max(1.0);
    let troops = p.troops;
    let troop_ratio = troops / max_t;
    let regen = p
        .live_troop_regen
        .unwrap_or_else(|| rules::troop_increase_rate(sim.config.ruleset, sim.config.difficulty, p, max_t));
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

    // Single pass over structures for ready silos, SAM domes, SAM interception capacity,
    // level-weighted economic protection (excluding SAMs from denominator!), and enemy silos!
    let sam_cd_dur = rules::sam_cooldown(sim.config.ruleset);
    let mut ready_silos = 0usize;
    let mut has_ready_city = false;
    let mut has_ready_port = false;
    let mut has_ready_fac = false;
    let mut has_ready_silo = false;
    let mut has_ready_sam = false;
    let mut my_sams: Vec<(u32, i64)> = Vec::new();
    let mut ready_sam_shots = 0usize;
    let mut enemy_silos_total = 0usize;
    let mut other_ports_count = 0usize;

    for s in &sim.structures {
        if !s.alive {
            continue;
        }
        if s.owner == pid {
            if s.is_ready() {
                match s.unit_type {
                    UnitType::City => has_ready_city = true,
                    UnitType::Port => has_ready_port = true,
                    UnitType::Factory => has_ready_fac = true,
                    UnitType::MissileSilo => {
                        has_ready_silo = true;
                        if s.cooldown_queue.len() < s.level as usize {
                            ready_silos += 1;
                        }
                    }
                    UnitType::SAMLauncher => {
                        has_ready_sam = true;
                        let r = sim
                            .map
                            .scaled_radius(rules::sam_range_full(sim.config.ruleset, s.level));
                        my_sams.push((s.tile, (r * r) as i64));
                        let active_cd = s
                            .cooldown_queue
                            .iter()
                            .filter(|&&lt| sim.tick < lt + sam_cd_dur)
                            .count();
                        ready_sam_shots += (s.level as usize).saturating_sub(active_cd);
                    }
                    _ => {}
                }
            }
        } else {
            if s.unit_type == UnitType::MissileSilo && !sim.is_allied(pid, s.owner) {
                enemy_silos_total += 1;
            }
            if s.is_ready() && s.unit_type == UnitType::Port && sim.can_trade(pid, s.owner) {
                other_ports_count += 1;
            }
        }
    }

    // Level-weighted economic & silo protection fraction (excludes SAMs from denominator!)
    let mut total_econ_weight = 0.0f32;
    let mut covered_econ_weight = 0.0f32;
    for s in &sim.structures {
        if !s.alive || s.owner != pid {
            continue;
        }
        let w = match s.unit_type {
            UnitType::City => 2.0 * (s.level as f32),
            UnitType::MissileSilo => 2.5 * (s.level as f32),
            UnitType::Factory | UnitType::Port => 1.5 * (s.level as f32),
            UnitType::DefensePost => 0.5 * (s.level as f32),
            _ => 0.0,
        };
        if w > 0.0 {
            total_econ_weight += w;
            if my_sams
                .iter()
                .any(|&(st, r2)| sim.map.dist_sq(st, s.tile) <= r2)
            {
                covered_econ_weight += w;
            }
        }
    }

    // Incoming enemy nukes targeting our territory
    let incoming_nukes = sim
        .nukes
        .iter()
        .filter(|n| n.alive && n.owner != pid && sim.owner(n.dst_tile) == pid)
        .count();

    // Fast single-pass shore & water-component scan (checks ALL adjacent water components!)
    let active_boats = sim.boats.iter().filter(|b| b.alive && b.owner == pid).count();
    let mut has_shore = false;
    let mut has_port_shore = false;
    let mut my_wcomps: HashSet<u16> = HashSet::new();
    for &sh in &sim.map.shore_tiles {
        if sim.owner(sh) == pid {
            has_shore = true;
            has_port_shore = true;
            let (wcs, wcnt) = sim.map.adjacent_water_comps(sh);
            for &wc in &wcs[..wcnt] {
                my_wcomps.insert(wc);
            }
        }
    }
    let mut reachable_shore_owners: HashSet<PlayerId> = HashSet::new();
    if !my_wcomps.is_empty() && active_boats < rules::MAX_BOATS {
        for &sh in &sim.map.shore_tiles {
            let ow = sim.owner(sh);
            if ow != pid && !reachable_shore_owners.contains(&ow) {
                let (wcs, wcnt) = sim.map.adjacent_water_comps(sh);
                if wcs[..wcnt].iter().any(|wc| my_wcomps.contains(wc)) {
                    reachable_shore_owners.insert(ow);
                }
            }
        }
    }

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

    // Build global feature vector (72 floats)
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
    g[41] = (sim
        .attacks
        .iter()
        .filter(|a| a.active && a.attacker == pid)
        .count() as f32)
        / 5.0;
    g[42] = if p.is_traitor(sim.tick) { 1.0 } else { 0.0 };
    g[43] = if p.is_traitor(sim.tick) {
        ((p.traitor_until - sim.tick) as f32) / 300.0
    } else {
        0.0
    };
    g[44] = if p.live_spawn_immune.unwrap_or(sim.tick < sim.start_tick + rules::SPAWN_IMMUNITY_TICKS) {
        1.0
    } else {
        0.0
    };
    g[45] = (sim.tick as f32) / (sim.config.max_ticks.max(1) as f32);
    g[46] = (my_rank / (alive_non_bots.len().max(1) as f64)) as f32;
    g[47] = ((p.num_tiles_owned as f64 - rank1_tiles) / non_fallout) as f32;
    g[48] = ((p.num_tiles_owned as f64 - rank2_tiles) / non_fallout) as f32;
    g[49] = ((alive_non_bots.len() as f32) / 16.0).min(1.5);
    g[50] = ((alive_bots as f32) / 24.0).min(1.5);
    g[51] = (active_allies as f32) / 3.0;
    g[52] = (incoming_reqs.len() as f32) / 3.0;
    g[53] = if sim.config.ruleset == Ruleset::FrontWars {
        1.0
    } else {
        0.0
    };
    g[54] = win_frac as f32;
    g[55] = if has_shore { 1.0 } else { 0.0 };
    g[56] = ((p.border_tiles.len() as f64) / sim.map.linear_scale / 500.0).min(3.0) as f32;
    g[57] = tn_border as f32;
    g[58] = (bot_border as f32) / (total_border_sum as f32);
    g[59] = (human_border as f32) / (total_border_sum as f32);
    g[60] = if total_econ_weight > 0.0 {
        (covered_econ_weight / total_econ_weight).clamp(0.0, 1.0)
    } else {
        0.0
    };
    g[61] = (sim.mirvs_launched as f32) / 5.0;
    g[62] = (other_ports_count as f32 / 8.0).min(2.0);
    g[63] = (sim.num_fallout_tiles as f32) / (sim.map.num_land_tiles.max(1) as f32);

    // New v3 high-signal features (g[64..72]): Reserve Intent + Nuclear Risk + Recent Income + SAM Capacity!
    let active_target_cost = state.target_cost(sim, pid);
    g[64] = if active_target_cost > 0 {
        ((p.gold as f64) / (active_target_cost as f64)).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    g[65] = if state.reserve_goal == ReserveGoal::SAM { 1.0 } else { 0.0 };
    g[66] = if state.reserve_goal == ReserveGoal::Silo { 1.0 } else { 0.0 };
    g[67] = match state.reserve_goal {
        ReserveGoal::Hydro => 0.5,
        ReserveGoal::MIRV => 1.0,
        _ => 0.0,
    };
    g[68] = ((incoming_nukes as f32) / 2.0).min(2.0);
    g[69] = ((enemy_silos_total as f32) / 5.0).min(2.0);
    g[70] = ((state.recent_gold_per_tick.max(0.0) + 1.0).ln() / 12.0).clamp(0.0, 2.0);
    g[71] = ((ready_sam_shots as f32) / 5.0).min(3.0);

    // New v6 high-signal features (g[72..80]): Difficulty, Compact/Normal scale, Absolute Pos,
    // Reserve age/readiness, Own Warships, and Incoming Boat Threat!
    let (my_cx, my_cy) = p.centroid();
    let incoming_boat_troops: f64 = sim
        .boats
        .iter()
        .filter(|b| b.alive && b.owner != pid && sim.owner(b.dst_tile) == pid)
        .map(|b| b.troops as f64)
        .sum();
    g[72] = match sim.config.difficulty {
        front_sim::Difficulty::Easy => 0.0,
        front_sim::Difficulty::Medium => 0.33,
        front_sim::Difficulty::Hard => 0.67,
        front_sim::Difficulty::Impossible => 1.0,
    };
    g[73] = if sim.map.is_compact_scale { 1.0 } else { 0.0 };
    g[74] = (my_cx / (sim.map.width.max(1) as f64)).clamp(0.0, 1.0) as f32;
    g[75] = (my_cy / (sim.map.height.max(1) as f64)).clamp(0.0, 1.0) as f32;
    g[76] = ((state.reserve_decisions_held as f32) / 120.0).min(1.5);
    g[77] = if active_target_cost > 0 && p.gold >= active_target_cost {
        1.0
    } else {
        0.0
    };
    g[78] = (p.owned_count(UnitType::Warship) as f32 / 4.0).min(2.0);
    g[79] = ((incoming_boat_troops / troops.max(100.0)) / 3.0).min(1.5) as f32;

    // =========================================================================
    // New v7 Mid-Game Commitment-Risk, Local-Front Exposure & Temporal Features (g[80..112])!
    // Directly gives the policy & ratio head post-send reserve vs bordering threats + combat memory!
    // =========================================================================
    let mut hostile_nbr_troops: Vec<(f64, PlayerId)> = Vec::new();
    let mut sum_hostile_border_troops = 0.0f64;
    let mut strongest_nbr_land_growth = 0.0f32;
    for (&nid, _) in &nbrs {
        if nid == 0 || sim.is_allied(pid, nid) {
            continue;
        }
        let nq = &sim.players[nid as usize];
        if !nq.alive || nq.player_type == PlayerType::Bot {
            continue;
        }
        hostile_nbr_troops.push((nq.troops, nid));
        sum_hostile_border_troops += nq.troops;
        if let Some(he) = state.player_hist.get(&nid) {
            let g_rate = ((nq.num_tiles_owned as f32 - he.tiles_ema) / he.tiles_ema.max(50.0)).clamp(-1.0, 1.0);
            if g_rate > strongest_nbr_land_growth {
                strongest_nbr_land_growth = g_rate;
            }
        }
    }
    hostile_nbr_troops.sort_by(|a, b| b.0.total_cmp(&a.0));
    let strongest_hostile_nbr = hostile_nbr_troops.first().map(|x| x.0).unwrap_or(0.0);
    let top2_hostile_nbr_sum = hostile_nbr_troops.iter().take(2).map(|x| x.0).sum::<f64>();

    // g[80..85]: post-send reserve vs strongest hostile neighbor for each ratio bucket
    // g[85..90]: post-send reserve vs top-2 hostile neighbors sum for each ratio bucket
    // g[90..95]: post-send troop/cap ratio for each ratio bucket
    for (ri, &rb) in RATIO_BUCKETS.iter().enumerate() {
        let rem = troops * (1.0 - rb);
        g[80 + ri] = if strongest_hostile_nbr > 100.0 {
            ((rem / strongest_hostile_nbr).min(3.0) / 3.0) as f32
        } else {
            1.0
        };
        g[85 + ri] = if top2_hostile_nbr_sum > 100.0 {
            ((rem / top2_hostile_nbr_sum).min(3.0) / 3.0) as f32
        } else {
            1.0
        };
        g[90 + ri] = (rem / max_t).clamp(0.0, 1.5) as f32;
    }
    g[95] = ((sum_hostile_border_troops / troops.max(100.0)).min(6.0) / 6.0) as f32;
    g[96] = ((top2_hostile_nbr_sum / troops.max(100.0)).min(6.0) / 6.0) as f32;
    g[97] = ((hostile_nbr_troops.len() as f32) / 6.0).min(1.5);
    // g[98] filled right after Top-16 selection (unrepresented hostile border threat!)

    // Temporal momentum & commitment accounting from ring buffer
    let hist_back = |steps_ago: usize| -> (f32, f32) {
        if state.hist_count == 0 {
            return (p.num_tiles_owned as f32, troop_ratio as f32);
        }
        let back = steps_ago.min(state.hist_count);
        let idx = (state.hist_cursor + HIST_LEN - back) % HIST_LEN;
        (state.own_tiles_hist[idx], state.own_tr_hist[idx])
    };
    let (tiles_4, tr_4) = hist_back(4);
    let (tiles_12, tr_12) = hist_back(12);
    let cur_t_f = p.num_tiles_owned as f32;
    g[99] = ((cur_t_f - tiles_4) / cur_t_f.max(50.0)).clamp(-1.0, 1.0);
    g[100] = ((cur_t_f - tiles_12) / cur_t_f.max(50.0)).clamp(-1.0, 1.0);
    g[101] = ((troop_ratio as f32) - tr_4).clamp(-1.0, 1.0);
    g[102] = ((troop_ratio as f32) - tr_12).clamp(-1.0, 1.0);
    let mut c4 = 0.0f32;
    let mut c12 = 0.0f32;
    for b in 1..=state.hist_count.min(12) {
        let idx = (state.hist_cursor + HIST_LEN - b) % HIST_LEN;
        let v = state.commit_hist[idx];
        c12 += v;
        if b <= 4 {
            c4 += v;
        }
    }
    g[103] = (c4 / (max_t as f32)).min(3.0) / 3.0;
    g[104] = (c12 / (max_t as f32)).min(4.0) / 4.0;
    g[105] = if state.last_counter_punch_tick > 0 && sim.tick <= state.last_counter_punch_tick + 60 {
        1.0 - ((sim.tick - state.last_counter_punch_tick) as f32 / 60.0)
    } else {
        0.0
    };
    let retreating_troops: f64 = sim
        .attacks
        .iter()
        .filter(|a| a.active && a.attacker == pid && a.retreating)
        .map(|a| a.troops)
        .sum();
    let own_boat_troops: f64 = sim
        .boats
        .iter()
        .filter(|b| b.alive && b.owner == pid)
        .map(|b| b.troops as f64)
        .sum();
    g[106] = (retreating_troops / max_t).min(1.5) as f32;
    g[107] = (own_boat_troops / max_t).min(1.5) as f32;
    g[108] = strongest_nbr_land_growth;
    g[109] = ((p.owned_count(UnitType::DefensePost) as f32) / 4.0).min(1.5);
    g[110] = if state.last_attack_tick > 0 {
        ((sim.tick.saturating_sub(state.last_attack_tick) as f32) / 100.0).min(1.0)
    } else {
        1.0
    };
    g[111] = state.land_eff_ema.clamp(-1.0, 1.0);

    // =========================================================================
    // Select Top-16 Entities with GUARANTEED quotas:
    //  - Up to 2 top global non-bot leaders (NEVER starved on 50-player maps!)
    //  - Up to 3 top active attackers (+ overflow attackers prioritized in fill!)
    //  - Up to 7 hostile bordering targets (4 strongest threats + 3 weakest crushable!)
    //  - Up to 2 active allies / incoming requests
    //  - Fill remaining slots cleanly from overflow attackers -> borders -> allies -> rivals!
    // =========================================================================
    let map_diag = ((sim.map.width as f64).powi(2) + (sim.map.height as f64).powi(2))
        .sqrt()
        .max(1.0);

    let mut q_leaders: Vec<(f64, PlayerId)> = Vec::new();
    let mut q_attackers: Vec<(f64, PlayerId)> = Vec::new();
    let mut q_hostile_strong: Vec<(f64, PlayerId)> = Vec::new();
    let mut q_hostile_edible: Vec<(f64, PlayerId)> = Vec::new();
    let mut q_naval: Vec<(f64, PlayerId)> = Vec::new();
    let mut q_allies_reqs: Vec<(f64, PlayerId)> = Vec::new();
    let mut q_others: Vec<(f64, PlayerId)> = Vec::new();

    for &(lid, ltiles) in alive_non_bots.iter().take(4) {
        if lid != pid {
            q_leaders.push((ltiles as f64, lid));
        }
    }

    for q in sim.players.iter().skip(1) {
        if !q.alive || q.id == pid {
            continue;
        }
        let q_share = (q.num_tiles_owned as f64) / non_fallout;
        let (qx, qy) = q.centroid();
        let dist = ((qx - my_cx).powi(2) + (qy - my_cy).powi(2)).sqrt() / map_diag;
        let is_allied = sim.is_allied(pid, q.id);

        if let Some(&inc) = incoming.get(&q.id) {
            q_attackers.push((1000.0 + inc / troops.max(100.0) * 100.0, q.id));
            continue;
        }
        if let Some(&sb) = nbrs.get(&q.id) {
            if !is_allied {
                let sc_strong = 400.0
                    + (sb as f64).ln_1p() * 18.0
                    + q_share * 240.0
                    + if q.player_type == PlayerType::Human { 95.0 } else if q.player_type == PlayerType::Nation { 45.0 } else { 15.0 }
                    + if q.is_traitor(sim.tick) { 120.0 } else { 0.0 }
                    + if q.id == rank1_id { 150.0 } else { 0.0 };
                q_hostile_strong.push((sc_strong, q.id));
                if q.troops < troops * 0.85 {
                    let ease = (troops / q.troops.max(500.0)).ln().clamp(0.0, 4.0);
                    let sc_eat = 300.0
                        + ease * 80.0
                        + q_share * 260.0
                        + (sb as f64).ln_1p() * 15.0
                        + if q.is_traitor(sim.tick) { 100.0 } else { 0.0 };
                    q_hostile_edible.push((sc_eat, q.id));
                }
                continue;
            }
        }
        if is_allied || incoming_reqs.contains(&q.id) {
            let sc = (if is_allied { 450.0 } else { 350.0 })
                + if nbrs.contains_key(&q.id) { 150.0 } else { 0.0 }
                + q_share * 200.0
                - dist * 30.0;
            q_allies_reqs.push((sc, q.id));
            continue;
        }
        let coastal = reachable_shore_owners.contains(&q.id);
        if coastal && !is_allied {
            let ease = (troops / q.troops.max(500.0)).ln().clamp(-1.0, 4.0);
            let sc_nav = 220.0
                + ease * 75.0
                + q_share * 320.0
                + if q.id == rank1_id { 180.0 } else { 0.0 }
                + if q.player_type == PlayerType::Human { 55.0 } else if q.player_type == PlayerType::Nation { 35.0 } else { 10.0 }
                - dist * 80.0;
            q_naval.push((sc_nav, q.id));
        }
        let sc = q_share * 350.0
            + if q.id == rank1_id { 250.0 } else { 0.0 }
            + if q.player_type == PlayerType::Human { 60.0 } else { 0.0 }
            + if coastal { 45.0 } else { 0.0 }
            - dist * 50.0;
        q_others.push((sc, q.id));
    }

    q_attackers.sort_by(|a, b| b.0.total_cmp(&a.0));
    q_hostile_strong.sort_by(|a, b| b.0.total_cmp(&a.0));
    q_hostile_edible.sort_by(|a, b| b.0.total_cmp(&a.0));
    q_naval.sort_by(|a, b| b.0.total_cmp(&a.0));
    q_allies_reqs.sort_by(|a, b| b.0.total_cmp(&a.0));
    q_others.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut selected_ids: Vec<PlayerId> = Vec::with_capacity(MAX_ENTITIES);
    let mut push_unique = |list: &[(f64, PlayerId)], limit: usize| {
        let mut added = 0usize;
        for &(_, eid) in list {
            if selected_ids.len() >= MAX_ENTITIES || added >= limit {
                break;
            }
            if !selected_ids.contains(&eid) {
                selected_ids.push(eid);
                added += 1;
            }
        }
    };
    // Guaranteed priority quotas (includes reachable overseas naval targets so continental leaders NEVER go blind!):
    push_unique(&q_leaders, 2);
    push_unique(&q_attackers, 3);
    push_unique(&q_hostile_strong, 4);
    push_unique(&q_hostile_edible, 3);
    push_unique(&q_naval, 2);
    push_unique(&q_allies_reqs, 2);
    // Overflow fill: remaining attackers FIRST, then borders, reachable naval targets, allies, and global rivals!
    push_unique(&q_attackers, MAX_ENTITIES);
    push_unique(&q_hostile_strong, MAX_ENTITIES);
    push_unique(&q_hostile_edible, MAX_ENTITIES);
    push_unique(&q_naval, MAX_ENTITIES);
    push_unique(&q_allies_reqs, MAX_ENTITIES);
    push_unique(&q_others, MAX_ENTITIES);

    let mut entities = [[0.0f32; ENTITY_DIM]; MAX_ENTITIES];
    let mut entity_ids = [0u16; MAX_ENTITIES];
    let mut entity_valid = [false; MAX_ENTITIES];

    for (slot, &eid) in selected_ids.iter().take(MAX_ENTITIES).enumerate() {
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

        let mut q_dps = 0usize;
        let mut q_sams_on_cd = 0usize;
        let mut q_sams_ready_total = 0usize;
        for s in &sim.structures {
            if s.is_ready() && s.owner == eid {
                if s.unit_type == UnitType::DefensePost {
                    q_dps += 1;
                } else if s.unit_type == UnitType::SAMLauncher {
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
        }
        let q_cities = q.owned_count(UnitType::City);
        let q_econ = q.owned_count(UnitType::Port) + q.owned_count(UnitType::Factory);
        let q_silos = q.owned_count(UnitType::MissileSilo);
        let q_sams = q.owned_count(UnitType::SAMLauncher);

        let coastal_reach = reachable_shore_owners.contains(&eid);
        let (qx, qy) = q.centroid();
        let dist = ((qx - my_cx).powi(2) + (qy - my_cy).powi(2)).sqrt() / map_diag;
        let q_v_tiles = (q.num_tiles_owned.max(1) as f64) * tile_weight;
        let q_density = q.troops / q_v_tiles;

        let sam_cd_frac = if q_sams_ready_total > 0 {
            (q_sams_on_cd as f32) / (q_sams_ready_total as f32)
        } else {
            0.0
        };
        let my_nuke_targeting = sim
            .nukes
            .iter()
            .any(|n| n.alive && n.owner == pid && sim.owner(n.dst_tile) == eid);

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
        e[25] = dist as f32;
        e[26] = (((q.gold as f64) + 1.0).ln() / 18.0) as f32;
        e[27] = if eid == rank1_id { 1.0 } else { 0.0 };
        e[28] = ((qx - my_cx) / (sim.map.width.max(1) as f64)) as f32;
        e[29] = ((qy - my_cy) / (sim.map.height.max(1) as f64)) as f32;
        let q_max_t = sim.max_troops(eid).max(1.0);
        let q_regen = q.live_troop_regen.unwrap_or_else(|| {
            rules::troop_increase_rate(sim.config.ruleset, sim.config.difficulty, q, q_max_t)
        });
        let q_boats_at_me: f64 = sim
            .boats
            .iter()
            .filter(|b| b.alive && b.owner == eid && sim.owner(b.dst_tile) == pid)
            .map(|b| b.troops as f64)
            .sum();
        let q_has_ready_silo = sim
            .structures
            .iter()
            .any(|s| s.is_ready() && s.owner == eid && s.unit_type == UnitType::MissileSilo);
        let q_nuke_ready = !sim.is_allied(pid, eid)
            && q_has_ready_silo
            && q.gold >= sim.unit_cost(eid, UnitType::AtomBomb);

        e[30] = sam_cd_frac;
        e[31] = if my_nuke_targeting { 1.0 } else { 0.0 };
        // New v6 entity features (e[32..38]): absolute coords for cross-attention, regen balance, naval, nuke threat!
        e[32] = (qx / (sim.map.width.max(1) as f64)).clamp(0.0, 1.0) as f32;
        e[33] = (qy / (sim.map.height.max(1) as f64)).clamp(0.0, 1.0) as f32;
        e[34] = (q_regen.max(0.0) / (regen.max(0.0) + q_regen.max(0.0) + 1.0)) as f32;
        e[35] = (q.owned_count(UnitType::Warship) as f32 / 4.0).min(2.0);
        e[36] = (q_boats_at_me / troops.max(100.0)).min(3.0) as f32;
        e[37] = if q_nuke_ready { 1.0 } else { 0.0 };

        // New v7 entity combat-memory, post-send exposure & fortification features (e[38..48])!
        let (q_land_g, q_tr_g, recent_my_atk, atk_prog, recent_their_atk) =
            if let Some(he) = state.player_hist.get(&eid) {
                let lg = ((q.num_tiles_owned as f32 - he.tiles_ema) / he.tiles_ema.max(50.0)).clamp(-1.0, 1.0);
                let tg = ((q.troops as f32 - he.troops_ema) / he.troops_ema.max(500.0)).clamp(-1.0, 1.0);
                let my_a = if he.last_attacked_by_me_tick > 0 && sim.tick <= he.last_attacked_by_me_tick + 60 {
                    1.0 - ((sim.tick - he.last_attacked_by_me_tick) as f32 / 60.0)
                } else {
                    0.0
                };
                let prog = if my_a > 0.0 && he.target_tiles_at_my_attack > 1.0 {
                    ((he.target_tiles_at_my_attack - q.num_tiles_owned as f32)
                        / he.target_tiles_at_my_attack.max(50.0))
                    .clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let their_a = if he.last_attacked_me_tick > 0 && sim.tick <= he.last_attacked_me_tick + 80 {
                    1.0 - ((sim.tick - he.last_attacked_me_tick) as f32 / 80.0)
                } else {
                    0.0
                };
                (lg, tg, my_a, prog, their_a)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };
        // Remaining reserve vs ALL OTHER hostile bordering neighbors if we commit 48% or 20% to this target!
        let other_hostile_troops = if shared_b > 0 && !sim.is_allied(pid, eid) && q.player_type != PlayerType::Bot {
            (sum_hostile_border_troops - q.troops).max(0.0)
        } else {
            sum_hostile_border_troops
        };
        let post48_vs_others = if other_hostile_troops > 100.0 {
            (((troops * 0.52) / other_hostile_troops).min(3.0) / 3.0) as f32
        } else {
            1.0
        };
        let post20_vs_others = if other_hostile_troops > 100.0 {
            (((troops * 0.80) / other_hostile_troops).min(3.0) / 3.0) as f32
        } else {
            1.0
        };
        let q_tr_ratio = (q.troops / q_max_t).clamp(0.0, 1.5) as f32;
        let q_out_troops: f64 = sim
            .attacks
            .iter()
            .filter(|a| a.active && a.attacker == eid)
            .map(|a| a.troops)
            .sum();
        let overextended = if q_tr_ratio < 0.36 || q_out_troops > q.troops * 0.55 {
            1.0
        } else {
            0.0
        };
        // Sample border DefensePost/terrain ruggedness around their centroid/structures
        let q_border_dp_frac = if shared_b > 0 && q_dps > 0 {
            (q_dps as f32 / 3.0).min(1.0)
        } else {
            0.0
        };
        let q_rugged = if shared_b > 0 && !q.border_tiles.is_empty() {
            let stp = (q.border_tiles.len() / 24).max(1);
            let mut mnt = 0u32;
            let mut tot = 0u32;
            for &bt in q.border_tiles.iter().step_by(stp) {
                tot += 1;
                match sim.map.terrain_type(bt) {
                    TerrainType::Mountain => mnt += 2,
                    TerrainType::Highland => mnt += 1,
                    _ => {}
                }
            }
            (mnt as f32 / (2 * tot.max(1)) as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };

        e[38] = q_land_g;
        e[39] = q_tr_g;
        e[40] = recent_my_atk;
        e[41] = atk_prog;
        e[42] = recent_their_atk;
        e[43] = q_border_dp_frac;
        e[44] = post48_vs_others;
        e[45] = post20_vs_others;
        e[46] = q_rugged;
        e[47] = overextended;
    }

    // Fill g[98]: hostile bordering threat NOT represented in Top-16 entity slots
    let mut omitted_hostile_troops = 0.0f64;
    for &(nt, nid) in &hostile_nbr_troops {
        if !entity_ids.iter().enumerate().any(|(i, &id)| entity_valid[i] && id == nid) {
            omitted_hostile_troops += nt;
        }
    }
    g[98] = ((omitted_hostile_troops / troops.max(100.0)).min(4.0) / 4.0) as f32;

    // =========================================================================
    // 10 x 16 x 16 Spatial Map Summary (channels 0..8 identical to v5; 8=allies, 9=enemy SAM/Silo!)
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
            let cx = ((x as usize * mg) / w).min(mg - 1);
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
                if sim.is_allied(pid, ow) {
                    map_grid[8 * mgg + ci] += 1.0;
                }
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
        map_grid[8 * mgg + ci] /= c;
    }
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
        if s.owner != pid
            && !sim.is_allied(pid, s.owner)
            && matches!(s.unit_type, UnitType::SAMLauncher | UnitType::MissileSilo)
        {
            map_grid[9 * mgg + ci] = (map_grid[9 * mgg + ci] + 0.4).min(2.0);
        }
    }
    let bstep = (p.border_tiles.len() / 128).max(1);
    for &bt in p.border_tiles.iter().step_by(bstep) {
        let (x, y) = sim.map.coords(bt);
        let cx = (((x as usize) * mg) / w).min(mg - 1);
        let cy = (((y as usize) * mg) / h).min(mg - 1);
        let ci = cy * mg + cx;
        map_grid[7 * mgg + ci] = (map_grid[7 * mgg + ci] + 0.15).min(1.5);
        // Ensure small initial spawns (e.g. 52 pixels on 2000x2000 Normal maps!) never vanish between stride samples!
        if map_grid[0 * mgg + ci] < 0.05 {
            map_grid[0 * mgg + ci] = 0.05;
        }
    }
    if p.num_tiles_owned > 0 {
        let cx = (((my_cx as usize) * mg) / w.max(1)).min(mg - 1);
        let cy = (((my_cy as usize) * mg) / h.max(1)).min(mg - 1);
        let ci = cy * mg + cx;
        if map_grid[0 * mgg + ci] < 0.08 {
            map_grid[0 * mgg + ci] = 0.08;
        }
    }
    // New v7 spatial channels (10 = active hostile incoming threat heat, 11 = hostile border army density!)
    for a in &sim.attacks {
        if a.active && a.target == pid && a.attacker != 0 {
            let (ax, ay) = sim.players[a.attacker as usize].centroid();
            let cx = (((ax as usize) * mg) / w.max(1)).min(mg - 1);
            let cy = (((ay as usize) * mg) / h.max(1)).min(mg - 1);
            let ci = cy * mg + cx;
            map_grid[10 * mgg + ci] =
                (map_grid[10 * mgg + ci] + (a.troops / troops.max(100.0)) as f32).min(3.0);
        }
    }
    for &(nt, nid) in &hostile_nbr_troops {
        let (nx, ny) = sim.players[nid as usize].centroid();
        let cx = (((nx as usize) * mg) / w.max(1)).min(mg - 1);
        let cy = (((ny as usize) * mg) / h.max(1)).min(mg - 1);
        let ci = cy * mg + cx;
        map_grid[11 * mgg + ci] =
            (map_grid[11 * mgg + ci] + (nt / troops.max(100.0)) as f32).min(3.0);
    }

    // =========================================================================
    // Exact Action Masks (coupled cleanly to game legality + persistent ReserveGoal!)
    // =========================================================================
    let mut mil_mask = [false; NUM_MIL_ACTIONS];
    mil_mask[0] = true; // Hold is always legal
    let has_troops = troops >= 200.0;
    let can_afford_boat_troops = troops * RATIO_BUCKETS[NUM_RATIO_ACTIONS - 1] >= 300.0;
    // Aggregate boat burst discipline (identical across PPO log-probs & live execution!):
    // Limit to 1 active expedition while under land threat or below safe home troop buffer,
    // while retaining full MAX_BOATS (3) multi-pronged invasions in safe/island endgames!
    let under_land_threat = total_in > troops * 0.08 || (human_border > 0 && troop_ratio < 0.62);
    let max_tactical_boats = if under_land_threat { 1 } else { rules::MAX_BOATS };
    let has_tn_shore_boat = can_afford_boat_troops
        && !nbrs.contains_key(&0)
        && active_boats < max_tactical_boats
        && reachable_shore_owners.contains(&0);
    if (has_troops && nbrs.contains_key(&0)) || has_tn_shore_boat {
        mil_mask[1] = true; // Expand Terra Nullius (land OR exact amphibious island-hop!)
    }
    let mut my_boat_counts: HashMap<PlayerId, usize> = HashMap::new();
    for b in &sim.boats {
        if b.alive && b.owner == pid {
            *my_boat_counts.entry(sim.owner(b.dst_tile)).or_insert(0) += 1;
        }
    }
    let no_hostile_land_nbr = hostile_nbr_troops.is_empty();
    let in_spawn_imm = sim.tick < sim.start_tick + rules::SPAWN_IMMUNITY_TICKS;
    for slot in 0..MAX_ENTITIES {
        if !entity_valid[slot] {
            continue;
        }
        let eid = entity_ids[slot];
        let q = &sim.players[eid as usize];
        let allied = sim.is_allied(pid, eid);
        let target_immune = q
            .live_spawn_immune
            .unwrap_or(in_spawn_imm && q.player_type != PlayerType::Bot);
        // NEVER permit direct attacks on allies — must emit BreakAlliance first (exact OpenFrontIO parity!)
        let can_hit = has_troops && !target_immune && !allied;
        let shares_land = nbrs.contains_key(&eid);
        if can_hit && shares_land {
            mil_mask[2 + slot] = true; // Land Attack
            mil_mask[2 + MAX_ENTITIES + slot] = true; // Encircle / Flank Attack
        }
        // Allow coordinated 2-boat assaults on the same overseas target when our continent is clear (`no_hostile_land_nbr`)!
        let max_boats_same_target = if no_hostile_land_nbr && !shares_land { 2 } else { 1 };
        let cur_boats_to_target = my_boat_counts.get(&eid).copied().unwrap_or(0);
        let boat_tactically_valid = cur_boats_to_target < max_boats_same_target
            && (!shares_land || q.num_tiles_owned * 2 >= p.num_tiles_owned);
        if can_hit
            && can_afford_boat_troops
            && entities[slot][24] > 0.5
            && active_boats < max_tactical_boats
            && boat_tactically_valid
        {
            mil_mask[2 + MAX_ENTITIES * 2 + slot] = true; // Amphibious Boat Attack
        }
    }
    if sim
        .attacks
        .iter()
        .any(|a| a.active && a.attacker == pid && a.target != 0 && !a.retreating)
    {
        mil_mask[50] = true;
    }
    if has_troops
        && incoming
            .keys()
            .any(|&aid| nbrs.contains_key(&aid) && !sim.is_allied(pid, aid))
    {
        mil_mask[51] = true;
    }

    let ratio_mask = [true; NUM_RATIO_ACTIONS];

    // Economy mask with persistent ReserveGoal support!
    let mut econ_mask = [false; NUM_ECON_ACTIONS];
    let gold = p.gold;
    let cities = p.owned_count(UnitType::City);
    let silos = p.owned_count(UnitType::MissileSilo);
    let sams = p.owned_count(UnitType::SAMLauncher);
    let inc_rate = state.recent_gold_per_tick.max(1.0) as f64;
    let silo_cost = sim.unit_cost(pid, UnitType::MissileSilo);
    let sam_cost = sim.unit_cost(pid, UnitType::SAMLauncher);
    let hydro_cost = sim.unit_cost(pid, UnitType::HydrogenBomb);
    let mirv_cost = sim.unit_cost(pid, UnitType::MIRV);

    let under_heavy_attack = total_in > troops * 0.25;
    let can_review_cancel = (state.reserve_decisions_held >= 12
        && state.reserve_decisions_held % 12 == 0)
        || under_heavy_attack;

    match state.reserve_goal {
        ReserveGoal::SAM => {
            if gold >= sam_cost {
                // Funded! Complete deterministically (new SAM first, else upgrade SAM, else clear/save)
                if front_sim::bots::find_best_sam_tile(sim, pid).is_some() {
                    econ_mask[9] = true;
                } else if has_ready_sam {
                    econ_mask[11] = true;
                } else {
                    econ_mask[0] = true;
                    econ_mask[14] = true;
                }
            } else {
                // Sticky saving: singleton {0} between periodic 12-decision review checkpoints
                // (or immediate review if under heavy attack!), avoiding repeated coin-flip cancellations!
                econ_mask[0] = true;
                if can_review_cancel {
                    econ_mask[14] = true;
                }
            }
        }
        ReserveGoal::Silo => {
            if gold >= silo_cost {
                if front_sim::bots::find_best_interior_tile(sim, pid).is_some() || has_ready_silo {
                    econ_mask[8] = true;
                } else {
                    econ_mask[0] = true;
                    econ_mask[14] = true;
                }
            } else {
                econ_mask[0] = true;
                if can_review_cancel {
                    econ_mask[14] = true;
                }
            }
        }
        ReserveGoal::Hydro => {
            econ_mask[0] = true;
            if gold >= hydro_cost || can_review_cancel {
                econ_mask[14] = true;
            }
        }
        ReserveGoal::MIRV => {
            econ_mask[0] = true;
            if gold >= mirv_cost || can_review_cancel {
                econ_mask[14] = true;
            }
        }
        ReserveGoal::None => {
            econ_mask[0] = true;
            let has_interior_spot = if gold >= 125_000 {
                front_sim::bots::find_best_interior_tile(sim, pid).is_some()
            } else {
                false
            };

            if gold >= sim.unit_cost(pid, UnitType::City) {
                if has_interior_spot || has_ready_city {
                    econ_mask[1] = true;
                }
                if has_ready_city {
                    econ_mask[2] = true;
                }
            }
            if gold >= sim.unit_cost(pid, UnitType::Port) {
                if has_port_shore
                    && (has_ready_port || front_sim::bots::find_best_port_tile(sim, pid).is_some())
                {
                    econ_mask[3] = true;
                }
                if has_ready_port {
                    econ_mask[4] = true;
                }
            }
            if gold >= sim.unit_cost(pid, UnitType::Factory) {
                if has_interior_spot || has_ready_fac {
                    econ_mask[5] = true;
                }
                if has_ready_fac {
                    econ_mask[6] = true;
                }
            }
            if gold >= sim.unit_cost(pid, UnitType::DefensePost)
                && cities >= 2
                && p.owned_count(UnitType::DefensePost) < 4
                && !p.border_tiles.is_empty()
                && front_sim::bots::find_best_defense_post_tile(sim, pid).is_some()
            {
                econ_mask[7] = true;
            }
            // Action 8: Build/Upgrade Silo immediately when affordable, OR initiate ReserveSilo when viable!
            if gold >= silo_cost {
                if has_interior_spot || has_ready_silo {
                    econ_mask[8] = true;
                }
            } else if cities >= 2 && silos < 12 {
                let est_ticks = ((silo_cost - gold) as f64) / inc_rate;
                if gold >= 250_000 || est_ticks <= 280.0 {
                    econ_mask[8] = true;
                }
            }
            // Action 9: Build NEW SAM immediately when affordable, OR initiate ReserveSAM when viable!
            if gold >= sam_cost {
                if front_sim::bots::find_best_sam_tile(sim, pid).is_some() || has_ready_sam {
                    econ_mask[9] = true;
                }
            } else if (cities >= 2 && enemy_silos_total > 0 || cities >= 3) && sams < 24 {
                let est_ticks = ((sam_cost - gold) as f64) / inc_rate;
                if gold >= 400_000 || est_ticks <= 340.0 {
                    econ_mask[9] = true;
                }
            }
            // Action 10: Build Warship (requires ready Port with accessible water tile!)
            if gold >= sim.unit_cost(pid, UnitType::Warship)
                && p.owned_count(UnitType::Warship) < 6
                && has_ready_port
                && sim.structures.iter().any(|s| {
                    s.is_ready()
                        && s.owner == pid
                        && s.unit_type == UnitType::Port
                        && sim.map.adjacent_water_comps(s.tile).1 > 0
                })
            {
                econ_mask[10] = true;
            }
            // Action 11: Upgrade existing SAM (separate from Build NEW SAM!)
            if gold >= sam_cost && has_ready_sam {
                econ_mask[11] = true;
            }
            // Action 12: Initiate ReserveHydrogenBomb (when owning a Silo and fundable in reasonable time!)
            if silos > 0 && cities >= 3 && gold < hydro_cost {
                let est_ticks = ((hydro_cost - gold) as f64) / inc_rate;
                if gold >= 1_000_000 || est_ticks <= 550.0 {
                    econ_mask[12] = true;
                }
            }
            // Action 13: Initiate ReserveMIRV
            if silos > 0 && cities >= 6 && gold < mirv_cost {
                let est_ticks = ((mirv_cost - gold) as f64) / inc_rate;
                if gold >= 7_000_000 || est_ticks <= 800.0 {
                    econ_mask[13] = true;
                }
            }
        }
    }

    // Special mask (Nukes + Diplomacy, enforcing shared budget with active ReserveGoal!)
    let mut special_mask = [false; NUM_SPECIAL_ACTIONS];
    special_mask[0] = true; // No-op always legal
    let reserve_active = state.reserve_goal != ReserveGoal::None;
    // Block Atom Bombs while actively reserving gold for SAM / Silo / Hydro / MIRV so budget isn't drained!
    let can_atom = !reserve_active && ready_silos > 0 && gold >= sim.unit_cost(pid, UnitType::AtomBomb);
    let can_hydro = ready_silos > 0
        && gold >= hydro_cost
        && matches!(state.reserve_goal, ReserveGoal::None | ReserveGoal::Hydro);
    let can_mirv = ready_silos > 0
        && gold >= mirv_cost
        && matches!(state.reserve_goal, ReserveGoal::None | ReserveGoal::MIRV);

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
        troops,
        tn_needs_boat: has_tn_shore_boat,
    }
}
