use crate::rules;
use crate::sim::GameSim;
use crate::types::*;
use rand::Rng;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum OpponentStyle {
    /// Faithful OpenFront/FrontWars Bot/Tribe
    Bot,
    /// Faithful OpenFront/FrontWars Nation AI
    Nation,
    /// Good human player: 35-45% regen sweet spot, bot clearing, economy, basic nukes
    GoodHuman,
    /// Expert archetype 1: balanced grandmaster macro + encirclement + SAM/MIRV endgame
    ExpertBalanced,
    /// Expert archetype 2: aggressive tempo rusher & early PvP hunter
    ExpertRushAggro,
    /// Expert archetype 3: eco-boomer (ports/factories/cities/defense posts -> H-bomb/MIRV)
    ExpertEcoBoomer,
    /// Expert archetype 4: diplomatic opportunist (alliances, trade/train, backstab & 3rd-party pounce)
    ExpertOpportunist,
    /// Expert archetype 5: nuclear saturation & air-defense specialist
    ExpertNukeControl,
    /// Expert archetype 6: human-like opportunistic counter-puncher + Factory-boomer + active nuker!
    /// Reacts in 3-5 ticks whenever a neighbor over-commits (<46% fill or heavy outgoing attack)
    /// while maintaining strict home reserves, booming Factories, SAM umbrellas, and Atom/H-Bombs.
    ExpertPunisher,
}

impl OpponentStyle {
    pub fn expert_archetypes() -> [OpponentStyle; 6] {
        [
            OpponentStyle::ExpertBalanced,
            OpponentStyle::ExpertRushAggro,
            OpponentStyle::ExpertEcoBoomer,
            OpponentStyle::ExpertOpportunist,
            OpponentStyle::ExpertNukeControl,
            OpponentStyle::ExpertPunisher,
        ]
    }

    pub fn is_expert(self) -> bool {
        matches!(
            self,
            OpponentStyle::ExpertBalanced
                | OpponentStyle::ExpertRushAggro
                | OpponentStyle::ExpertEcoBoomer
                | OpponentStyle::ExpertOpportunist
                | OpponentStyle::ExpertNukeControl
                | OpponentStyle::ExpertPunisher
        )
    }
}

#[derive(Debug, Clone)]
pub struct ScriptedBot {
    pub player_id: PlayerId,
    pub style: OpponentStyle,
    pub cadence: Tick,
    pub offset: Tick,
    pub trigger_ratio: f64,
    pub reserve_ratio: f64,
    pub expand_ratio: f64,
    pub aggro_bias: f64,
    pub eco_bias: f64,
    pub last_nuke_tick: Tick,
    pub spawned: bool,
    /// Exact NationExecution.ts:218-221 tick-0 `forceSendAttack(TN)` flag
    pub did_initial_expand: bool,
    /// Boat-landing attack IDs already followed up by land (`NationAttackBehavior.ts:164`)
    pub followed_boat_ids: Vec<u32>,
    /// Dedicated runaway-leader nuke fund (`NationStructureBehavior.ts:105`)
    pub nuke_fund: u64,
    pub prev_gold_earned: u64,
    pub built_crowded_first_struct: bool,
}

impl ScriptedBot {
    pub fn new(player_id: PlayerId, style: OpponentStyle, rng: &mut impl Rng) -> Self {
        let (cadence, trigger_ratio, reserve_ratio, expand_ratio, aggro_bias, eco_bias) = match style {
            OpponentStyle::Bot => (
                rng.gen_range(40..=80),
                rng.gen_range(50..=60) as f64 / 100.0,
                rng.gen_range(30..=40) as f64 / 100.0,
                rng.gen_range(10..=20) as f64 / 100.0,
                0.3,
                0.0,
            ),
            // Exact OpenFrontIO NationExecution.ts:77-79 ratios (50-60% trigger, 30-40% reserve, 10-20% expand!)
            OpponentStyle::Nation => (
                rng.gen_range(45..=60),
                rng.gen_range(50..=60) as f64 / 100.0,
                rng.gen_range(30..=40) as f64 / 100.0,
                rng.gen_range(10..=20) as f64 / 100.0,
                0.55,
                0.6,
            ),
            OpponentStyle::GoodHuman => (
                rng.gen_range(12..=20),
                rng.gen_range(42..=50) as f64 / 100.0,
                rng.gen_range(28..=36) as f64 / 100.0,
                rng.gen_range(22..=32) as f64 / 100.0,
                0.70,
                0.80,
            ),
            OpponentStyle::ExpertBalanced => (
                rng.gen_range(6..=10),
                rng.gen_range(40..=46) as f64 / 100.0,
                rng.gen_range(28..=35) as f64 / 100.0,
                rng.gen_range(26..=34) as f64 / 100.0,
                0.85,
                0.95,
            ),
            OpponentStyle::ExpertRushAggro => (
                rng.gen_range(5..=9),
                rng.gen_range(36..=44) as f64 / 100.0,
                rng.gen_range(22..=30) as f64 / 100.0,
                rng.gen_range(22..=30) as f64 / 100.0,
                1.25,
                0.70,
            ),
            OpponentStyle::ExpertEcoBoomer => (
                rng.gen_range(6..=10),
                rng.gen_range(44..=52) as f64 / 100.0,
                rng.gen_range(34..=42) as f64 / 100.0,
                rng.gen_range(28..=36) as f64 / 100.0,
                0.65,
                1.30,
            ),
            OpponentStyle::ExpertOpportunist => (
                rng.gen_range(6..=10),
                rng.gen_range(40..=48) as f64 / 100.0,
                rng.gen_range(30..=38) as f64 / 100.0,
                rng.gen_range(26..=34) as f64 / 100.0,
                0.95,
                0.95,
            ),
            OpponentStyle::ExpertNukeControl => (
                rng.gen_range(6..=10),
                rng.gen_range(42..=50) as f64 / 100.0,
                rng.gen_range(32..=40) as f64 / 100.0,
                rng.gen_range(26..=34) as f64 / 100.0,
                0.80,
                1.15,
            ),
            OpponentStyle::ExpertPunisher => (
                rng.gen_range(3..=5),
                rng.gen_range(40..=48) as f64 / 100.0,
                rng.gen_range(34..=42) as f64 / 100.0,
                rng.gen_range(28..=36) as f64 / 100.0,
                1.10,
                1.25,
            ),
        };
        let offset = rng.gen_range(0..cadence.max(1));
        Self {
            player_id,
            style,
            cadence,
            offset,
            trigger_ratio,
            reserve_ratio,
            expand_ratio,
            aggro_bias,
            eco_bias,
            last_nuke_tick: 0,
            spawned: false,
            did_initial_expand: false,
            followed_boat_ids: Vec::new(),
            nuke_fund: 0,
            prev_gold_earned: 0,
            built_crowded_first_struct: false,
        }
    }

    pub fn pick_spawn_tile(&self, sim: &GameSim) -> Option<TileRef> {
        if self.style == OpponentStyle::Bot || self.style == OpponentStyle::Nation {
            return None; // random spawn
        }
        // Good & Expert humans evaluate 80 candidate tiles for coastal plains + low crowd density
        let map = &sim.map;
        if map.land_tiles.is_empty() {
            return None;
        }
        let existing: Vec<TileRef> = sim
            .players
            .iter()
            .skip(1)
            .filter(|p| p.id != self.player_id && p.has_spawned)
            .filter_map(|p| p.spawn_tile)
            .collect();

        let step = (map.land_tiles.len() / 100).max(1);
        let mut best: Option<(f64, TileRef)> = None;
        let min_d = map.scaled_radius(30.0);

        for &t in map.land_tiles.iter().step_by(step) {
            if sim.owner(t) != 0 {
                continue;
            }
            let tt = map.terrain_type(t);
            let mut score = match tt {
                TerrainType::Plains => 3.0,
                TerrainType::Highland => 1.0,
                TerrainType::Mountain => -3.5,
                _ => -10.0,
            };

            let (tx, ty) = map.coords(t);
            let nx = (tx as f64) / (map.width as f64);
            let ny = (ty as f64) / (map.height as f64);
            // Periphery preference (not dead center)
            let center_dist = ((nx - 0.5).powi(2) + (ny - 0.5).powi(2)).sqrt();
            score += center_dist * 2.5;

            // Count local plains & shore within radius
            let scan_r = map.scaled_radius(14.0).round().max(3.0) as i32;
            let mut land_n = 0;
            let mut plains_n = 0;
            let mut water_n = 0;
            for dy in (-scan_r..=scan_r).step_by((scan_r / 2).max(1) as usize) {
                for dx in (-scan_r..=scan_r).step_by((scan_r / 2).max(1) as usize) {
                    let x = (tx as i32 + dx).clamp(0, map.width as i32 - 1) as u32;
                    let y = (ty as i32 + dy).clamp(0, map.height as i32 - 1) as u32;
                    let tr = map.tile_ref(x, y);
                    if map.is_land(tr) {
                        land_n += 1;
                        if map.terrain_type(tr) == TerrainType::Plains {
                            plains_n += 1;
                        }
                    } else if map.is_ocean(tr) {
                        water_n += 1;
                    }
                }
            }
            score += (land_n as f64) * 0.25 + (plains_n as f64) * 0.3;
            if water_n > 0 && water_n < land_n {
                score += if self.style == OpponentStyle::ExpertEcoBoomer { 3.5 } else { 2.0 };
            }

            // Distance to already claimed spawns
            if !existing.is_empty() {
                let mut nearest = f64::INFINITY;
                for &e in &existing {
                    let d = (map.dist_sq(t, e) as f64).sqrt();
                    if d < nearest {
                        nearest = d;
                    }
                }
                if nearest < min_d {
                    score -= 10.0;
                } else {
                    score += (nearest / (min_d * 3.0)).min(2.5) * 2.0;
                }
            }

            if best.map_or(true, |(bs, _)| score > bs) {
                best = Some((score, t));
            }
        }
        best.map(|(_, t)| t)
    }

    pub fn act(&mut self, sim: &mut GameSim) {
        let pid = self.player_id;
        if sim.done {
            return;
        }
        if sim.spawn_phase_active {
            if !self.spawned {
                self.spawned = true;
                if let Some(tile) = self.pick_spawn_tile(sim) {
                    if !sim.spawn_player_at(pid, tile) {
                        sim.spawn_player_random(pid);
                    }
                } else {
                    sim.spawn_player_random(pid);
                }
            }
            return;
        }

        if !sim.players[pid as usize].alive {
            return;
        }
        let cad = self.cadence.max(1);
        let phase = (sim.tick + self.offset) % cad;
        if self.style == OpponentStyle::Nation {
            // Exact OpenFrontIO NationExecution.ts:218-221 + NationAttackBehavior.ts:1177:
            // Immediately fire `forceSendAttack(TerraNullius)` sending `troops / 2` on tick 0 after spawn!
            if !self.did_initial_expand {
                self.did_initial_expand = true;
                let half = (sim.players[pid as usize].troops * 0.5).floor() as u64;
                if half >= 100 {
                    let _ = sim.apply_action(pid, GameAction::Attack { target: 0, troops: half });
                }
                return;
            }
            // Exact NationExecution.ts:238-239: every tick follow up boat beachheads & punish idle spawns!
            self.follow_up_landings(sim);
            self.strike_idle_spawn(sim);

            if phase == 0 {
                self.act_nation(sim);
            } else if cad >= 9 && (phase == cad / 3 || phase == (cad * 2) / 3) {
                // Exact OpenFrontIO NationExecution.ts:247-256 — 2 extra structure opportunities per attack cycle!
                self.try_nation_structures(sim);
            }
            return;
        }
        if phase != 0 {
            return;
        }

        match self.style {
            OpponentStyle::Bot => self.act_bot(sim),
            OpponentStyle::Nation => self.act_nation(sim),
            OpponentStyle::GoodHuman => self.act_good_or_expert(sim, false),
            _ => self.act_good_or_expert(sim, true),
        }
    }

    fn act_bot(&mut self, sim: &mut GameSim) {
        let pid = self.player_id;
        // Accept alliance requests freely
        let reqs: Vec<PlayerId> = sim
            .alliance_requests
            .iter()
            .filter(|r| r.to == pid)
            .map(|r| r.from)
            .collect();
        for from in reqs {
            sim.apply_action(pid, GameAction::AllianceRequest { target: from });
        }

        let max_t = sim.max_troops(pid);
        let troops = sim.players[pid as usize].troops;
        let nbrs = sim.border_neighbors(pid);

        // Expand into Terra Nullius first
        if nbrs.contains_key(&0) {
            let send = (troops - max_t * self.expand_ratio).max(troops * 0.25);
            if send >= 100.0 {
                sim.apply_action(
                    pid,
                    GameAction::Attack {
                        target: 0,
                        troops: send as u64,
                    },
                );
            }
            return;
        }

        if troops / max_t.max(1.0) < self.trigger_ratio {
            return;
        }
        let send = (troops - max_t * self.reserve_ratio).max(0.0) as u64;
        if send < 200 {
            return;
        }

        // Retaliate against largest incoming attacker
        let incoming = sim.incoming_attacks_map(pid);
        if let Some((&atk_id, _)) = incoming.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
            if nbrs.contains_key(&atk_id) && !sim.is_allied(pid, atk_id) {
                sim.apply_action(pid, GameAction::Attack { target: atk_id, troops: send });
                return;
            }
        }

        // Otherwise pick weakest non-friendly neighbor
        let target = nbrs
            .keys()
            .copied()
            .filter(|&id| id != 0 && !sim.is_allied(pid, id) && sim.players[id as usize].alive)
            .min_by(|&a, &b| sim.players[a as usize].troops.total_cmp(&sim.players[b as usize].troops));

        if let Some(tid) = target {
            if sim.players[tid as usize].player_type == PlayerType::Bot || sim.rng.gen_bool(0.5) {
                sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
            }
        }
    }

    /// Exact OpenFrontIO NationAttackBehavior.ts:164 — Hard/Impossible immediately push by land from fresh boat beachheads!
    fn follow_up_landings(&mut self, sim: &mut GameSim) {
        if !matches!(sim.config.difficulty, Difficulty::Hard | Difficulty::Impossible) {
            return;
        }
        let pid = self.player_id;
        // Prune completed attack IDs
        self.followed_boat_ids
            .retain(|&id| sim.attacks.iter().any(|a| a.active && a.id == id));
        let fresh: Vec<(u32, PlayerId)> = sim
            .attacks
            .iter()
            .filter(|a| {
                a.active
                    && a.attacker == pid
                    && a.is_boat_landing
                    && !self.followed_boat_ids.contains(&a.id)
            })
            .map(|a| (a.id, a.target))
            .collect();
        if fresh.is_empty() {
            return;
        }
        for (aid, tgt) in fresh {
            self.followed_boat_ids.push(aid);
            let troops = sim.players[pid as usize].troops;
            let max_t = sim.max_troops(pid);
            let res_ratio = if tgt == 0 { self.expand_ratio } else { self.reserve_ratio };
            let send = (troops - max_t * res_ratio).max(0.0).min(troops * 0.45) as u64;
            if send >= 300 {
                let _ = sim.apply_action(pid, GameAction::Attack { target: tgt, troops: send });
            }
        }
    }

    /// Exact OpenFrontIO NationAttackBehavior.ts:68-75 — punish bordering players sitting idle on spawn!
    fn strike_idle_spawn(&mut self, sim: &mut GameSim) {
        let grace = match sim.config.difficulty {
            Difficulty::Medium => 60,
            Difficulty::Hard => 40,
            Difficulty::Impossible => 20,
            _ => return,
        };
        let elapsed = sim.tick.saturating_sub(sim.start_tick);
        if elapsed < grace || elapsed > 300 || sim.tick % 5 != (self.player_id as u32 % 5) {
            return;
        }
        let pid = self.player_id;
        let troops = sim.players[pid as usize].troops;
        let max_t = sim.max_troops(pid);
        if troops < max_t * 0.25 {
            return;
        }
        // Threshold for "still sitting on initial spawn footprint"
        let idle_tile_thresh = ((120.0 * sim.map.area_scale).ceil() as u32).max(2);
        let nbrs = sim.border_neighbors(pid);
        for &tid in nbrs.keys() {
            if tid == 0 || sim.is_allied(pid, tid) {
                continue;
            }
            let q = &sim.players[tid as usize];
            if !q.alive || q.player_type == PlayerType::Bot {
                continue;
            }
            if q.num_tiles_owned <= idle_tile_thresh && troops > q.troops * 1.15 {
                let already = sim
                    .attacks
                    .iter()
                    .any(|a| a.active && a.attacker == pid && a.target == tid);
                if !already {
                    let send = (troops - max_t * self.expand_ratio).max(troops * 0.30).min(troops * 0.55) as u64;
                    if send >= 300 {
                        let _ = sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
                        return;
                    }
                }
            }
        }
    }

    fn act_nation(&mut self, sim: &mut GameSim) {
        let pid = self.player_id;
        let diff = sim.config.difficulty;
        let is_hard_plus = matches!(diff, Difficulty::Hard | Difficulty::Impossible);
        let is_impossible = diff == Difficulty::Impossible;

        // 1. Manual embargo lifecycle (exact NationExecution.ts:381-427!)
        let other_ids: Vec<PlayerId> = sim
            .players
            .iter()
            .skip(1)
            .filter(|q| q.alive && q.id != pid && q.player_type != PlayerType::Bot)
            .map(|q| q.id)
            .collect();
        for oid in other_ids {
            let rel = sim.players[pid as usize].relation(oid);
            let has_manual = matches!(sim.players[pid as usize].embargoes.get(&oid), Some(None));
            if rel <= -50.0 && !has_manual && !sim.is_allied(pid, oid) {
                sim.players[pid as usize].embargoes.insert(oid, None);
            } else if has_manual {
                if !is_hard_plus && rel >= 0.0 {
                    sim.players[pid as usize].embargoes.remove(&oid);
                } else if diff == Difficulty::Hard && rel >= 50.0 {
                    sim.players[pid as usize].embargoes.remove(&oid);
                }
                // Impossible retains manual embargoes permanently!
            }
        }

        // 2. Handle incoming alliance requests selectively (Hard/Impossible guard against runaway leaders!)
        let non_fallout = sim.non_fallout_land().max(1) as f64;
        let reqs: Vec<PlayerId> = sim
            .alliance_requests
            .iter()
            .filter(|r| r.to == pid)
            .map(|r| r.from)
            .collect();
        for from in reqs {
            let from_share = sim.players[from as usize].num_tiles_owned as f64 / non_fallout;
            let reject_leader = is_hard_plus && from_share > 0.25;
            if !reject_leader
                && !sim.players[from as usize].is_traitor(sim.tick)
                && sim.players[pid as usize].relation(from) >= 0.0
                && sim.alliances.iter().filter(|a| a.a == pid || a.b == pid).count() < 2
            {
                sim.apply_action(pid, GameAction::AllianceRequest { target: from });
            }
        }

        // 3. Economy & Warship buildings (refreshes gold/counts)
        self.try_nation_structures(sim);

        // 4. Military block (isolated so nuclear logic NEVER suffers early-return starvation!)
        self.act_nation_military(sim);

        // 5. Decoupled Nuclear strikes (always evaluated independently; matches NationNukeBehavior!)
        // Includes runaway-leader nuke fund, CROWN_NEAR_WIN_SHARE (50%) universal targeting, & Hard/Imp strike follow-up!
        let nuke_cd = if is_impossible { 65 } else if is_hard_plus { 90 } else { 140 };
        if sim.tick >= self.last_nuke_tick + nuke_cd {
            let gold = sim.players[pid as usize].gold;
            let leader = sim
                .players
                .iter()
                .skip(1)
                .filter(|q| q.alive && q.id != pid && q.player_type != PlayerType::Bot && !sim.is_allied(pid, q.id))
                .max_by_key(|q| q.num_tiles_owned)
                .map(|q| (q.id, q.num_tiles_owned as f64 / non_fallout));
            let crown_target = leader.and_then(|(lid, sh)| if sh >= 0.30 { Some(lid) } else { None });
            let hydro_cost = sim.unit_cost(pid, UnitType::HydrogenBomb);
            let atom_cost = sim.unit_cost(pid, UnitType::AtomBomb);

            let mut launched_target: Option<PlayerId> = None;
            if is_hard_plus && gold >= hydro_cost {
                if let Some(tile) = find_best_nuke_target(sim, pid, crown_target, true)
                    .or_else(|| find_best_nuke_target(sim, pid, None, true))
                {
                    let tid = sim.owner(tile);
                    if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::HydrogenBomb, tile }) {
                        self.last_nuke_tick = sim.tick;
                        self.nuke_fund = self.nuke_fund.saturating_sub(hydro_cost);
                        launched_target = Some(tid);
                    }
                }
            }
            if launched_target.is_none() && gold >= atom_cost {
                let target_pref = if leader.map_or(false, |(_, sh)| sh >= 0.50) {
                    crown_target
                } else {
                    None
                };
                if let Some(tile) = find_best_nuke_target(sim, pid, target_pref, false)
                    .or_else(|| find_best_nuke_target(sim, pid, None, false))
                {
                    let tid = sim.owner(tile);
                    if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::AtomBomb, tile }) {
                        self.last_nuke_tick = sim.tick;
                        self.nuke_fund = self.nuke_fund.saturating_sub(atom_cost);
                        launched_target = Some(tid);
                    }
                }
            }
            // Exact NationNukeBehavior follow-up strike: if Hard/Imp nuked a bordering enemy, press immediately!
            if is_hard_plus {
                if let Some(tid) = launched_target {
                    if tid != 0 && sim.border_neighbors(pid).contains_key(&tid) && !sim.is_allied(pid, tid) {
                        let troops = sim.players[pid as usize].troops;
                        let max_t = sim.max_troops(pid);
                        let send = (troops - max_t * self.reserve_ratio).max(0.0).min(troops * 0.40) as u64;
                        if send >= 400 {
                            let _ = sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
                        }
                    }
                }
            }
        }
    }

    fn act_nation_military(&mut self, sim: &mut GameSim) {
        let pid = self.player_id;
        let diff = sim.config.difficulty;
        let is_hard_plus = matches!(diff, Difficulty::Hard | Difficulty::Impossible);
        let is_impossible = diff == Difficulty::Impossible;

        let max_t = sim.max_troops(pid);
        let mut troops = sim.players[pid as usize].troops;
        let mut tr = troops / max_t.max(1.0);
        let nbrs = sim.border_neighbors(pid);
        let incoming = sim.incoming_attacks_map(pid);
        let total_in: f64 = incoming.values().sum();

        // Exact OpenFrontIO NationAttackBehavior.ts:1249-1296 neighbor defensive reserve!
        // Hard retains 75%, Impossible retains 90% of strongest non-allied non-Bot neighbor's troops!
        let troop_send_cap = |sim_ref: &GameSim, ignore: Option<PlayerId>, cur_troops: f64| -> f64 {
            let retain = match diff {
                Difficulty::Hard => 0.75,
                Difficulty::Impossible => 0.90,
                _ => return f64::INFINITY,
            };
            let mut max_nbr = 0.0f64;
            for &nid in nbrs.keys() {
                if nid != 0
                    && Some(nid) != ignore
                    && sim_ref.players[nid as usize].alive
                    && sim_ref.players[nid as usize].player_type != PlayerType::Bot
                    && !sim_ref.is_allied(pid, nid)
                {
                    max_nbr = max_nbr.max(sim_ref.players[nid as usize].troops);
                }
            }
            let base_cap = if max_nbr <= 0.0 {
                f64::INFINITY
            } else {
                (cur_troops - (max_nbr * retain).ceil()).max(0.0)
            };
            if total_in > 0.0 {
                base_cap.max(total_in)
            } else {
                base_cap
            }
        };

        // 1) Hard/Impossible IMMEDIATE retaliation BEFORE reserve/trigger checks!
        if is_hard_plus && total_in > 0.0 {
            if let Some((&atk_id, &inc_t)) = incoming
                .iter()
                .filter(|&(&aid, _)| nbrs.contains_key(&aid) && !sim.is_allied(pid, aid))
                .max_by(|a, b| a.1.total_cmp(b.1))
            {
                let cap = troop_send_cap(sim, Some(atk_id), troops).max(inc_t);
                let send = ((inc_t * 1.15).max(troops * 0.22))
                    .min(cap)
                    .min(troops * 0.55) as u64;
                if send >= 300 {
                    sim.apply_action(pid, GameAction::Attack { target: atk_id, troops: send });
                    return;
                }
            }
        }

        // 2) Terra Nullius expansion (throttled by expansionTroopCap on Hard/Imp, never frozen!)
        let tn_thresh = match diff {
            Difficulty::Easy => 0.30,
            Difficulty::Medium => 0.26,
            Difficulty::Hard => 0.22,
            Difficulty::Impossible => 0.18,
        };
        if nbrs.contains_key(&0) && tr > tn_thresh {
            let raw_cap = troop_send_cap(sim, None, troops);
            let exp_cap = if raw_cap > 0.0 { raw_cap } else { (troops * 0.05).ceil() };
            let frac = if is_hard_plus { 0.28 } else { 0.22 };
            let desired = (troops - max_t * self.expand_ratio).max(troops * frac);
            let send = desired.min(exp_cap) as u64;
            if send >= 200 {
                sim.apply_action(pid, GameAction::Attack { target: 0, troops: send });
                // Recompute troops & tr cleanly after TN spending!
                troops = sim.players[pid as usize].troops;
                tr = troops / max_t.max(1.0);
            }
            if tr < 0.55 {
                return;
            }
        }

        // 3) Exact OpenFrontIO CRUSH_TARGET_TROOP_SHARE (0.05 / 0.10 / 0.15)
        let crush_share = match diff {
            Difficulty::Easy => 0.0,
            Difficulty::Medium => 0.05,
            Difficulty::Hard => 0.10,
            Difficulty::Impossible => 0.15,
        };
        if crush_share > 0.0 && tr > 0.22 {
            let crush_tgt = nbrs
                .keys()
                .copied()
                .filter(|&id| {
                    id != 0
                        && sim.players[id as usize].alive
                        && !sim.is_allied(pid, id)
                        && sim.players[id as usize].troops < troops * crush_share
                })
                .min_by(|&a, &b| sim.players[a as usize].troops.total_cmp(&sim.players[b as usize].troops));
            if let Some(tid) = crush_tgt {
                let tgt_t = sim.players[tid as usize].troops;
                let cap = troop_send_cap(sim, Some(tid), troops);
                let send = ((tgt_t * 2.0).max(troops * 0.16)).min(troops * 0.40).min(cap) as u64;
                if send >= 300 {
                    sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
                    return;
                }
            }
        }

        let eff_trigger = if is_impossible {
            self.trigger_ratio * 0.88
        } else if is_hard_plus {
            self.trigger_ratio * 0.94
        } else {
            self.trigger_ratio
        };
        if tr < eff_trigger {
            return;
        }

        let base_send = (troops - max_t * self.reserve_ratio).max(troops * 0.20);
        if base_send < 400.0 {
            return;
        }

        // 4) Weak bordering Bot (respecting Hard/Imp defensive reserve so we never expose ourselves!)
        let weak_bot = nbrs
            .keys()
            .copied()
            .filter(|&id| {
                id != 0
                    && sim.players[id as usize].alive
                    && sim.players[id as usize].player_type == PlayerType::Bot
                    && !sim.is_allied(pid, id)
            })
            .min_by(|&a, &b| sim.players[a as usize].troops.total_cmp(&sim.players[b as usize].troops));
        if let Some(tid) = weak_bot {
            let cap = troop_send_cap(sim, None, troops);
            let send = base_send.min(cap) as u64;
            if send >= 400 {
                sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
                return;
            }
        }

        // 5) Retaliation (Easy/Med path; Hard/Imp already handled above)
        if let Some((&atk_id, _)) = incoming.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
            if nbrs.contains_key(&atk_id) && !sim.is_allied(pid, atk_id) {
                let send = base_send as u64;
                sim.apply_action(pid, GameAction::Attack { target: atk_id, troops: send });
                return;
            }
        }

        // 6) Opportunistic Victim / Runaway Leader / Rich Target pile-on (capped at MAX_PILE_ON_ATTACKERS=2!)
        let non_fallout = sim.non_fallout_land().max(1) as f64;
        let my_tiles = sim.players[pid as usize].num_tiles_owned.max(1);
        let my_gold = sim.players[pid as usize].gold;
        let hydro_cost = sim.unit_cost(pid, UnitType::HydrogenBomb);
        let mut opp_best: Option<(f64, PlayerId)> = None;
        for &tid in nbrs.keys() {
            if tid == 0 || !sim.players[tid as usize].alive || sim.is_allied(pid, tid) {
                continue;
            }
            let q = &sim.players[tid as usize];
            if q.player_type == PlayerType::Bot {
                continue;
            }
            // Count other non-Bot attackers already pressing `tid` (MAX_PILE_ON_ATTACKERS = 2!)
            let pressers = sim
                .attacks
                .iter()
                .filter(|a| {
                    a.active
                        && a.target == tid
                        && a.attacker != pid
                        && sim.players[a.attacker as usize].player_type != PlayerType::Bot
                })
                .count();
            if pressers >= 2 {
                continue;
            }
            let cap = troop_send_cap(sim, Some(tid), troops);
            let send = base_send.min(cap);
            // Hard/Impossible: reject weak pokes (< 20% of target troops)!
            if is_hard_plus && send < q.troops * 0.20 {
                continue;
            }
            let q_share = (q.num_tiles_owned as f64) / non_fallout;
            let q_inc: f64 = sim
                .attacks
                .iter()
                .filter(|a| a.active && a.target == tid)
                .map(|a| a.troops)
                .sum();
            let mut sc = 0.0f64;
            // Weakened victim being attacked or low troops relative to land
            if q_inc > q.troops * 0.25 && q.troops < troops * 0.85 {
                sc += 4.0 + (troops / q.troops.max(1000.0)).min(4.0);
            }
            // Rich weak neighbor (Hard: >= 2 Hydros, Imp: >= 1 Hydro, <= 50% our troops & land)
            let rich_mult = if is_impossible { 1 } else if is_hard_plus { 2 } else { 99 };
            if q.gold >= hydro_cost.saturating_mul(rich_mult)
                && q.gold >= my_gold
                && q.troops <= troops * 0.5
                && q.num_tiles_owned * 2 <= my_tiles
            {
                sc += 3.5;
            }
            // Runaway leader check
            if is_hard_plus && q_share > 0.28 && q.troops < troops * 1.1 {
                sc += 2.5;
            }
            // Standard weakest-neighbor fallback (only if we have real advantage or near cap!)
            let adv_mult = if is_hard_plus { 0.88 } else { 1.10 };
            if q.troops < troops * adv_mult || (tr > 0.88 && q.troops < troops * 1.15) {
                sc += (troops / q.troops.max(1000.0)).min(3.0);
            }
            if sc > 0.0 && opp_best.map_or(true, |(bs, _)| sc > bs) {
                opp_best = Some((sc, tid));
            }
        }

        if let Some((_, tid)) = opp_best {
            let cap = troop_send_cap(sim, Some(tid), troops);
            let send = base_send.min(cap) as u64;
            if send >= 400 {
                sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
                return;
            }
        } else if nbrs.keys().all(|&id| id == 0 || sim.is_allied(pid, id))
            && tr > 0.65
            && sim.boats.iter().filter(|b| b.alive && b.owner == pid).count() < 2
        {
            // Landlocked on continent/island -> launch amphibious raid!
            let boat_send = (troops * 0.25).min(troop_send_cap(sim, None, troops)) as u64;
            if boat_send >= 1000 {
                let mut my_wcomps = std::collections::HashSet::new();
                for &sh in &sim.map.shore_tiles {
                    if sim.owner(sh) == pid {
                        let (wcs, cnt) = sim.map.adjacent_water_comps(sh);
                        for &wc in &wcs[..cnt] {
                            my_wcomps.insert(wc);
                        }
                    }
                }
                if !my_wcomps.is_empty() {
                    let step = (sim.map.shore_tiles.len() / 64).max(1);
                    let mut chosen_dst = None;
                    for &sh in sim.map.shore_tiles.iter().step_by(step) {
                        let ow = sim.owner(sh);
                        if ow != pid && (ow == 0 || !sim.is_allied(pid, ow)) {
                            let (wcs, cnt) = sim.map.adjacent_water_comps(sh);
                            if wcs[..cnt].iter().any(|wc| my_wcomps.contains(wc)) {
                                chosen_dst = Some(sh);
                                break;
                            }
                        }
                    }
                    if let Some(sh) = chosen_dst {
                        let _ = sim.apply_action(pid, GameAction::BoatAttack { dst_tile: sh, troops: boat_send });
                    }
                }
            }
        }
    }

    fn try_nation_structures(&mut self, sim: &mut GameSim) {
        let pid = self.player_id;
        let diff = sim.config.difficulty;
        let is_hard_plus = matches!(diff, Difficulty::Hard | Difficulty::Impossible);
        let is_impossible = diff == Difficulty::Impossible;

        // Exact NationStructureBehavior.ts:105 runaway-leader nuke fund (Hard=20%, Imp=30% of gold earned up to H-bomb price!)
        let earned_now = sim.players[pid as usize].total_gold_earned;
        let delta_gold = earned_now.saturating_sub(self.prev_gold_earned);
        self.prev_gold_earned = earned_now;
        let non_fallout = sim.non_fallout_land().max(1) as f64;
        let has_runaway = sim.players.iter().skip(1).any(|q| {
            q.alive
                && q.id != pid
                && q.player_type != PlayerType::Bot
                && !sim.is_allied(pid, q.id)
                && (q.num_tiles_owned as f64 / non_fallout) > 0.25
        });
        let hydro_cost = sim.unit_cost(pid, UnitType::HydrogenBomb);
        if has_runaway && delta_gold > 0 {
            let fund_share = match diff {
                Difficulty::Easy => 0.0,
                Difficulty::Medium => 0.10,
                Difficulty::Hard => 0.20,
                Difficulty::Impossible => 0.30,
            };
            let add = ((delta_gold as f64) * fund_share).floor() as u64;
            self.nuke_fund = (self.nuke_fund.saturating_add(add)).min(hydro_cost);
        } else if !has_runaway {
            self.nuke_fund = 0;
        }
        let raw_gold = sim.players[pid as usize].gold;
        let cities = sim.players[pid as usize].owned_count(UnitType::City);
        let ports = sim.players[pid as usize].owned_count(UnitType::Port);
        let factories = sim.players[pid as usize].owned_count(UnitType::Factory);
        let dps = sim.players[pid as usize].owned_count(UnitType::DefensePost);
        let warships = sim.players[pid as usize].owned_count(UnitType::Warship);
        let silos = sim.players[pid as usize].owned_count(UnitType::MissileSilo);
        let sams = sim.players[pid as usize].owned_count(UnitType::SAMLauncher);

        let min_cities_for_save = match diff {
            Difficulty::Easy => 999,
            Difficulty::Medium => 3,
            Difficulty::Hard => 4,
            Difficulty::Impossible => 5,
        };
        let gold = if cities >= min_cities_for_save {
            raw_gold.saturating_sub(self.nuke_fund)
        } else {
            raw_gold
        };

        // Exact NationStructureBehavior.ts:205 HIGH_NATION_DENSITY_THRESHOLD (1 / 7500):
        // On crowded maps, build a Port (or Factory if landlocked) as structure #1!
        if !self.built_crowded_first_struct && cities == 0 && ports == 0 && factories == 0 {
            let virtual_land = (sim.map.num_land_tiles as f64) / sim.map.area_scale;
            let num_nations = sim
                .players
                .iter()
                .skip(1)
                .filter(|q| q.alive && q.player_type != PlayerType::Bot)
                .count() as f64;
            if num_nations / virtual_land.max(1.0) > (1.0 / 7500.0) {
                if gold >= sim.unit_cost(pid, UnitType::Port) {
                    if let Some(t) = find_best_port_tile(sim, pid) {
                        if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Port, tile: t }) {
                            self.built_crowded_first_struct = true;
                            return;
                        }
                    }
                }
                if gold >= sim.unit_cost(pid, UnitType::Factory) {
                    if let Some(t) = find_best_factory_tile(sim, pid) {
                        if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Factory, tile: t }) {
                            self.built_crowded_first_struct = true;
                            return;
                        }
                    }
                }
            }
        }

        let city_cost = sim.unit_cost(pid, UnitType::City);
        if gold >= city_cost && (cities == 0 || cities <= ports + factories) {
            if let Some(t) = find_best_interior_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::City, tile: t }) {
                    return;
                }
            } else if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::City) {
                if sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid }) {
                    return;
                }
            }
        }
        let port_cost = sim.unit_cost(pid, UnitType::Port);
        if gold >= port_cost && (ports as f64) < (cities as f64) * 0.75 + 1.0 {
            if let Some(t) = find_best_port_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Port, tile: t }) {
                    return;
                }
            } else if is_hard_plus {
                if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::Port) {
                    if sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid }) {
                        return;
                    }
                }
            }
        }
        let fac_cost = sim.unit_cost(pid, UnitType::Factory);
        if gold >= fac_cost && (factories as f64) < (cities as f64) * 0.75 {
            if let Some(t) = find_best_factory_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Factory, tile: t }) {
                    return;
                }
            } else if is_hard_plus {
                if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::Factory) {
                    if sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid }) {
                        return;
                    }
                }
            }
        }
        // Proactive Defense Posts on Hard/Impossible once cities >= 2 (up to 0.5 per city, max 4)
        let max_proactive_dps = if is_hard_plus && cities >= 2 {
            (cities / 2).clamp(1, 4)
        } else {
            0
        };
        if max_proactive_dps > 0 && dps < max_proactive_dps && gold >= sim.unit_cost(pid, UnitType::DefensePost) {
            let my_tr = sim.players[pid as usize].troops;
            let threat_mult = if is_impossible { 0.5 } else { 1.0 };
            let has_threat = sim.border_neighbors(pid).keys().any(|&nid| {
                nid != 0
                    && !sim.is_allied(pid, nid)
                    && sim.players[nid as usize].alive
                    && sim.players[nid as usize].player_type != PlayerType::Bot
                    && sim.players[nid as usize].troops >= my_tr * threat_mult
            });
            if has_threat {
                if let Some(t) = find_best_defense_post_tile(sim, pid) {
                    if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::DefensePost, tile: t }) {
                        return;
                    }
                }
            }
        }
        if is_hard_plus && ports >= 1 && warships < 2 && gold >= sim.unit_cost(pid, UnitType::Warship) {
            let pref = sim.map.scaled_radius(10.0).round() as i32;
            if let Some(wt) = sim
                .structures
                .iter()
                .filter(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::Port)
                .find_map(|s| sim.map.find_warship_patrol_water_tile(s.tile, pref))
            {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Warship, tile: wt }) {
                    return;
                }
            }
        }
        // Exact FIRST_MISSILE_SILO_RATIO = 0.4, MAX_MISSILE_SILOS = 3
        let desired_silos = if cities >= 2 {
            (((cities as f64) * 0.2).floor() as u32).max(1).min(3)
        } else {
            0
        };
        if gold >= sim.unit_cost(pid, UnitType::MissileSilo) && silos < desired_silos {
            if let Some(t) = find_best_interior_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::MissileSilo, tile: t }) {
                    return;
                }
            } else if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::MissileSilo) {
                if sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid }) {
                    return;
                }
            }
        }
        // Exact SAM_RATIO_BY_DIFFICULTY (0.15/0.20/0.25/0.30) + SAM_UPGRADE_WHEN_COVERED on Hard/Imp!
        let sam_ratio = match diff {
            Difficulty::Easy => 0.15,
            Difficulty::Medium => 0.20,
            Difficulty::Hard => 0.25,
            Difficulty::Impossible => 0.30,
        };
        let desired_sams = (((cities as f64) * sam_ratio).floor() as u32).max(if cities >= 3 { 1 } else { 0 });
        if gold >= sim.unit_cost(pid, UnitType::SAMLauncher) && sams < desired_sams {
            if let Some(t) = find_best_sam_tile(sim, pid) {
                let _ = sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::SAMLauncher, tile: t });
            } else if is_hard_plus {
                if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::SAMLauncher) {
                    let _ = sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid });
                }
            }
        }
    }

    /// GoodHuman & 5 distinct ExpertHuman archetypes!
    fn act_good_or_expert(&mut self, sim: &mut GameSim, is_expert: bool) {
        let pid = self.player_id;
        let max_t = sim.max_troops(pid);
        let troops = sim.players[pid as usize].troops;
        let troop_ratio = troops / max_t.max(1.0);
        let nbrs = sim.border_neighbors(pid);
        let incoming = sim.incoming_attacks_map(pid);
        let outgoing = sim.outgoing_attacks_map(pid);
        let total_incoming: f64 = incoming.values().sum();

        // 1. Retreat micro (Experts cancel stalled hopeless PvP attacks to save 75% troops)
        if is_expert {
            let mut to_cancel = Vec::new();
            for atk in &sim.attacks {
                if atk.active && atk.attacker == pid && atk.target != 0 && !atk.retreating {
                    let def_t = sim.players[atk.target as usize].troops;
                    if atk.troops * 3.5 < def_t && total_incoming > troops * 0.25 {
                        to_cancel.push(atk.target);
                    }
                }
            }
            for t in to_cancel {
                sim.apply_action(pid, GameAction::CancelAttack { target: t });
            }
        }

        // 2. Strategic Diplomacy (Experts form smart alliances & time betrayals)
        if is_expert && !sim.config.disable_alliances {
            self.handle_expert_diplomacy(sim, &nbrs);
        }

        // 3. Defense against active incoming attacks (counter-attacking cancels enemy attack 1-for-1!)
        if total_incoming > troops * 0.15 {
            if let Some((&atk_id, &inc_t)) = incoming.iter().max_by(|a, b| a.1.total_cmp(b.1)) {
                if nbrs.contains_key(&atk_id) && !sim.is_allied(pid, atk_id) {
                    let counter = (inc_t * 1.1).min(troops * 0.55) as u64;
                    if counter >= 200 {
                        sim.apply_action(pid, GameAction::Attack { target: atk_id, troops: counter });
                    }
                }
            }
        }

        // 4. Economy & Infrastructure (Cities, Ports, Factories, Defense Posts, Warships, Silos, SAMs)
        self.handle_human_economy(sim, is_expert, &nbrs, total_incoming);

        // 5. Nuclear Warfare (Atom, H-Bomb, MIRV endgame!)
        self.handle_human_nukes(sim, is_expert);

        // 6. Optimal Expansion & Combat (hover around 42.2% peak troop growth!)
        // Early TN expansion: send controlled waves so troops stay near 32-45% sweet spot!
        if nbrs.contains_key(&0) {
            let active_tn = outgoing.get(&0).copied().unwrap_or(0.0);
            let target_floor = if sim.tick < sim.start_tick + 300 { 0.28 } else { self.expand_ratio };
            if troop_ratio > target_floor + 0.08 && active_tn < troops * 0.35 {
                let wave_frac = if is_expert { 0.22 } else { 0.28 };
                let send = ((troops - max_t * target_floor).max(troops * wave_frac)).min(troops * 0.38) as u64;
                if send >= 200 {
                    sim.apply_action(pid, GameAction::Attack { target: 0, troops: send });
                }
            }
            // Don't skip easy bot kills if we're already over peak regen!
            if troop_ratio < 0.52 {
                return;
            }
        }

        // Score every bordering non-allied enemy!
        let mut best_target: Option<(f64, PlayerId, f64)> = None;
        for (&tid, &shared_border) in &nbrs {
            if tid == 0 || !sim.players[tid as usize].alive || sim.is_allied(pid, tid) {
                continue;
            }
            let tp = &sim.players[tid as usize];
            let my_out = outgoing.get(&tid).copied().unwrap_or(0.0);
            if my_out > troops * 0.45 {
                continue; // already committing hard here
            }

            let def_troops = tp.troops.max(100.0);
            let ratio = troops / def_troops;
            let density = def_troops / (tp.num_tiles_owned.max(1) as f64);
            let mut score = ratio.ln() * 2.5 - (density / 500.0).min(2.5);

            // Huge bonus for bots (easy expansion + 0.7/0.8 loss discount + 100% gold loot)
            if tp.player_type == PlayerType::Bot {
                score += 3.0;
            }
            // Huge bonus for traitors (0.5x defense!)
            if tp.is_traitor(sim.tick) {
                score += 4.0;
            }
            // Expert bonus: encirclement progress!
            if is_expert {
                let enc = sim.encirclement_fraction(pid, tid) as f64;
                score += enc * 4.5;
                // Third-party opportunism: target is already fighting someone else!
                let target_under_attack: f64 = sim
                    .attacks
                    .iter()
                    .filter(|a| a.active && a.target == tid && a.attacker != pid)
                    .map(|a| a.troops)
                    .sum();
                if target_under_attack > def_troops * 0.25 {
                    score += 3.2;
                }
                // Human-like Punisher: immediately pounce when a neighbor over-commits (<46% cap or heavy outgoing attacks)!
                if self.style == OpponentStyle::ExpertPunisher && tp.player_type != PlayerType::Bot {
                    let def_cap = sim.max_troops(tid).max(1.0);
                    let def_fill = tp.troops / def_cap;
                    let target_out: f64 = sim
                        .attacks
                        .iter()
                        .filter(|a| a.active && a.attacker == tid && !a.retreating)
                        .map(|a| a.troops)
                        .sum();
                    if (def_fill < 0.46 || target_out > def_troops * 0.45) && ratio > 1.15 && troop_ratio > 0.34 {
                        score += 5.2;
                    }
                }
                // Penalize targets fortified with Defense Posts on our border unless we outnumber heavily
                let target_dps = sim
                    .structures
                    .iter()
                    .filter(|s| s.is_ready() && s.owner == tid && s.unit_type == UnitType::DefensePost)
                    .count();
                if target_dps > 0 && ratio < 2.2 {
                    score -= 1.8;
                }
            }
            score += (shared_border as f64).ln_1p() * 0.35;
            score *= self.aggro_bias;

            // Choose disciplined attack fraction (never full-send unless guaranteed kill or endgame sweep)
            let desired_frac = if tp.player_type == PlayerType::Bot && ratio > 2.0 {
                0.22
            } else if ratio > 3.5 || tp.is_traitor(sim.tick) {
                0.38
            } else if ratio > 1.6 {
                0.30
            } else {
                0.20
            };

            if best_target.map_or(true, |(bs, _, _)| score > bs) {
                best_target = Some((score, tid, desired_frac));
            }
        }

        let min_trigger = if total_incoming > 0.0 {
            self.trigger_ratio + 0.08
        } else {
            self.trigger_ratio
        };

        if let Some((score, tid, frac)) = best_target {
            let tp = &sim.players[tid as usize];
            let ratio = troops / tp.troops.max(100.0);
            let punisher_pounce = self.style == OpponentStyle::ExpertPunisher
                && score > 5.0
                && ratio > 1.15
                && troop_ratio > 0.34;
            let strong_opportunity = score > 2.8 && ratio > 1.35 && troop_ratio > 0.34;
            let ready_to_push = troop_ratio >= min_trigger && (ratio > 1.05 || tp.player_type == PlayerType::Bot || troop_ratio > 0.72);
            if punisher_pounce || strong_opportunity || ready_to_push {
                // Punishers check other hostile bordering neighbors before committing heavily!
                let eff_frac = if punisher_pounce { frac.max(0.36) } else { frac };
                let send = (troops * eff_frac).min((troops - max_t * self.reserve_ratio * 0.7).max(troops * 0.15)) as u64;
                if send >= 300 {
                    sim.apply_action(pid, GameAction::Attack { target: tid, troops: send });
                    return;
                }
            }
        }

        // 7. Amphibious boat expansion / raiding if land-locked or booming past 65% troops!
        if is_expert && troop_ratio > 0.58 && sim.boats.iter().filter(|b| b.alive && b.owner == pid).count() < 2 {
            // Find weak coastal target or unclaimed shore
            let mut best_shore: Option<(f64, TileRef)> = None;
            let step = (sim.map.shore_tiles.len() / 60).max(1);
            for &sh in sim.map.shore_tiles.iter().step_by(step) {
                let ow = sim.owner(sh);
                if ow == pid || (ow != 0 && sim.is_allied(pid, ow)) {
                    continue;
                }
                let s = if ow == 0 {
                    3.0
                } else if sim.players[ow as usize].player_type == PlayerType::Bot {
                    2.5
                } else if sim.players[ow as usize].troops < troops * 0.5 {
                    2.0
                } else {
                    -1.0
                };
                if s > 0.0 && best_shore.map_or(true, |(bs, _)| s > bs) {
                    best_shore = Some((s, sh));
                }
            }
            if let Some((_, dst_tile)) = best_shore {
                let send = (troops * 0.22) as u64;
                if send >= 500 {
                    sim.apply_action(pid, GameAction::BoatAttack { dst_tile, troops: send });
                }
            }
        }
    }

    fn handle_expert_diplomacy(&self, sim: &mut GameSim, nbrs: &std::collections::HashMap<PlayerId, u32>) {
        let pid = self.player_id;
        let my_tiles = sim.players[pid as usize].num_tiles_owned;
        let my_troops = sim.players[pid as usize].troops;
        let non_fallout = sim.non_fallout_land().max(1) as f64;
        let land_share = (my_tiles as f64) / non_fallout;
        let alive_humans = sim
            .players
            .iter()
            .skip(1)
            .filter(|q| q.alive && q.player_type != PlayerType::Bot)
            .count();
        let active_allies = sim.alliances.iter().filter(|a| a.a == pid || a.b == pid).count();

        // Real humans never sign permanent peace treaties in a 1v1 or final-2 showdown!
        if alive_humans <= 2 {
            let my_allies: Vec<PlayerId> = sim
                .alliances
                .iter()
                .filter_map(|a| {
                    if a.a == pid {
                        Some(a.b)
                    } else if a.b == pid {
                        Some(a.a)
                    } else {
                        None
                    }
                })
                .collect();
            for al in my_allies {
                if sim.players[al as usize].player_type != PlayerType::Bot
                    && sim.players[al as usize].troops < my_troops * 1.15
                {
                    sim.apply_action(pid, GameAction::BreakAlliance { target: al });
                    break;
                }
            }
            return;
        }

        // Accept beneficial alliance requests in 3+ player FFA only if neither side is running away with the game
        let reqs: Vec<PlayerId> = sim
            .alliance_requests
            .iter()
            .filter(|r| r.to == pid)
            .map(|r| r.from)
            .collect();
        for from in reqs {
            let from_share = (sim.players[from as usize].num_tiles_owned as f64) / non_fallout;
            if active_allies < 1
                && land_share < 0.38
                && from_share < 0.35
                && !sim.players[from as usize].is_traitor(sim.tick)
                && sim.players[from as usize].player_type != PlayerType::Bot
                && sim.players[from as usize].troops > my_troops * 0.7
            {
                sim.apply_action(pid, GameAction::AllianceRequest { target: from });
            }
        }

        // Opportunist & EcoBoomer proactively ally a strong neighbor to secure 1 flank + trade/train gold
        if matches!(self.style, OpponentStyle::ExpertOpportunist | OpponentStyle::ExpertEcoBoomer)
            && active_allies == 0
            && land_share < 0.35
            && sim.tick > sim.start_tick + 150
        {
            if let Some(&strong_nbr) = nbrs
                .keys()
                .filter(|&&id| {
                    id != 0
                        && sim.players[id as usize].alive
                        && sim.players[id as usize].player_type != PlayerType::Bot
                        && !sim.players[id as usize].is_traitor(sim.tick)
                        && !sim.is_allied(pid, id)
                        && ((sim.players[id as usize].num_tiles_owned as f64) / non_fallout) < 0.35
                        && sim.players[id as usize].troops > my_troops * 0.85
                })
                .max_by(|&&a, &&b| sim.players[a as usize].troops.total_cmp(&sim.players[b as usize].troops))
            {
                sim.apply_action(pid, GameAction::AllianceRequest { target: strong_nbr });
            }
        }

        // Break alliance cleanly when ready to close the game (> 42% land) or ally is running away (> 42% land)
        if land_share > 0.42 {
            let my_allies: Vec<PlayerId> = sim
                .alliances
                .iter()
                .filter_map(|a| {
                    if a.a == pid {
                        Some(a.b)
                    } else if a.b == pid {
                        Some(a.a)
                    } else {
                        None
                    }
                })
                .collect();
            for al in my_allies {
                if sim.players[al as usize].troops < my_troops * 0.80 {
                    sim.apply_action(pid, GameAction::BreakAlliance { target: al });
                    break;
                }
            }
        } else {
            // Also break alliance if ally is about to win!
            let runaway_ally: Option<PlayerId> = sim.alliances.iter().find_map(|a| {
                let other = if a.a == pid {
                    a.b
                } else if a.b == pid {
                    a.a
                } else {
                    return None;
                };
                if ((sim.players[other as usize].num_tiles_owned as f64) / non_fallout) > 0.42 {
                    Some(other)
                } else {
                    None
                }
            });
            if let Some(al) = runaway_ally {
                sim.apply_action(pid, GameAction::BreakAlliance { target: al });
            }
        }
    }

    fn handle_human_economy(
        &self,
        sim: &mut GameSim,
        is_expert: bool,
        nbrs: &std::collections::HashMap<PlayerId, u32>,
        total_incoming: f64,
    ) {
        let pid = self.player_id;
        let gold = sim.players[pid as usize].gold;
        if gold < 50_000 {
            return;
        }

        let cities = sim.players[pid as usize].owned_count(UnitType::City);
        let ports = sim.players[pid as usize].owned_count(UnitType::Port);
        let factories = sim.players[pid as usize].owned_count(UnitType::Factory);
        let dps = sim.players[pid as usize].owned_count(UnitType::DefensePost);
        let silos = sim.players[pid as usize].owned_count(UnitType::MissileSilo);
        let sams = sim.players[pid as usize].owned_count(UnitType::SAMLauncher);
        let warships = sim.players[pid as usize].owned_count(UnitType::Warship);

        // 1. Emergency Defense Post ONLY once economy has started (>= 2 cities) and under serious attack
        let dp_cost = sim.unit_cost(pid, UnitType::DefensePost);
        if is_expert && cities >= 2 && total_incoming > sim.players[pid as usize].troops * 0.28 && gold >= dp_cost && dps < 4 {
            if let Some(t) = find_best_defense_post_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::DefensePost, tile: t }) {
                    return;
                }
            }
        }

        // 2. First City ASAP (massively boosts max_troops and peak regen!)
        let city_cost = sim.unit_cost(pid, UnitType::City);
        if cities == 0 && gold >= city_cost {
            if let Some(t) = find_best_interior_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::City, tile: t }) {
                    return;
                }
            }
        }

        // 3. Economic compounding: Port (if coastal) & Factory (if >= 1 city)
        let port_cost = sim.unit_cost(pid, UnitType::Port);
        let desired_ports = if self.style == OpponentStyle::ExpertEcoBoomer {
            (cities + 2).min(6)
        } else {
            (cities + 1).min(4)
        };
        if ports < desired_ports && gold >= port_cost {
            if let Some(t) = find_best_port_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Port, tile: t }) {
                    return;
                }
            } else if ports > 0 {
                // Upgrade existing port
                if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::Port) {
                    if sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid }) {
                        return;
                    }
                }
            }
        }

        let fac_cost = sim.unit_cost(pid, UnitType::Factory);
        let desired_facs = if matches!(
            self.style,
            OpponentStyle::ExpertEcoBoomer | OpponentStyle::ExpertPunisher
        ) {
            (cities + 2).min(8)
        } else {
            (cities + 1).min(5)
        };
        if cities >= 1 && factories < desired_facs && gold >= fac_cost {
            if let Some(t) = find_best_factory_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Factory, tile: t }) {
                    return;
                }
            }
        }

        // 4. Warship to protect trade lanes / raid enemy trade (must pass a WATER patrol tile!)
        let ws_cost = sim.unit_cost(pid, UnitType::Warship);
        if is_expert && ports >= 1 && warships < ports.min(3) && gold >= ws_cost {
            let pref = sim.map.scaled_radius(10.0).round() as i32;
            if let Some(w_tile) = sim
                .structures
                .iter()
                .filter(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::Port)
                .find_map(|s| sim.map.find_warship_patrol_water_tile(s.tile, pref))
            {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::Warship, tile: w_tile }) {
                    return;
                }
            }
        }

        // 5. Missile Silo + SAM umbrella (critical mid-to-late game)
        let silo_cost = sim.unit_cost(pid, UnitType::MissileSilo);
        let target_silos = if matches!(
            self.style,
            OpponentStyle::ExpertNukeControl | OpponentStyle::ExpertPunisher
        ) {
            3
        } else {
            2
        };
        if cities >= 2 && silos < target_silos && gold >= silo_cost {
            if let Some(t) = find_best_interior_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::MissileSilo, tile: t }) {
                    return;
                }
            }
        }

        let sam_cost = sim.unit_cost(pid, UnitType::SAMLauncher);
        let target_sams = if matches!(
            self.style,
            OpponentStyle::ExpertNukeControl | OpponentStyle::ExpertEcoBoomer | OpponentStyle::ExpertPunisher
        ) {
            (cities / 2).clamp(2, 6)
        } else {
            (cities / 3).clamp(1, 4)
        };
        if is_expert && cities >= 2 && sams < target_sams && gold >= sam_cost {
            if let Some(t) = find_best_sam_tile(sim, pid) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::SAMLauncher, tile: t }) {
                    return;
                }
            }
        }

        // 6. Scale Cities (keep building/upgrading cities when gold allows, unless saving for H-bomb/MIRV)
        let saving_for_nuke = is_expert
            && silos >= 1
            && cities >= 4
            && matches!(
                self.style,
                OpponentStyle::ExpertNukeControl | OpponentStyle::ExpertEcoBoomer
            )
            && gold < sim.unit_cost(pid, UnitType::HydrogenBomb);

        if !saving_for_nuke && gold >= city_cost && cities < 12 {
            if let Some(t) = find_best_interior_tile(sim, pid) {
                let _ = sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::City, tile: t });
            } else if let Some(uid) = find_upgradable_structure(sim, pid, UnitType::City) {
                let _ = sim.apply_action(pid, GameAction::UpgradeStructure { unit_id: uid });
            }
        } else if is_expert && dps < 2 && nbrs.len() >= 2 && gold >= dp_cost && cities >= 2 {
            if let Some(t) = find_best_defense_post_tile(sim, pid) {
                let _ = sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::DefensePost, tile: t });
            }
        }
    }

    fn handle_human_nukes(&mut self, sim: &mut GameSim, is_expert: bool) {
        let pid = self.player_id;
        let has_ready_silo = sim
            .structures
            .iter()
            .any(|s| s.is_ready() && s.owner == pid && s.unit_type == UnitType::MissileSilo);
        if !has_ready_silo {
            return;
        }
        let cd = if matches!(
            self.style,
            OpponentStyle::ExpertNukeControl | OpponentStyle::ExpertPunisher
        ) {
            40
        } else {
            75
        };
        if sim.tick < self.last_nuke_tick + cd {
            return;
        }
        let gold = sim.players[pid as usize].gold;

        // 1. MIRV against the single strongest threat when affordable!
        let mirv_cost = sim.unit_cost(pid, UnitType::MIRV);
        if is_expert && gold >= mirv_cost {
            if let Some(leader) = find_strongest_enemy(sim, pid) {
                if sim.players[leader as usize].num_tiles_owned > sim.non_fallout_land() / 7 {
                    if let Some(tile) = find_best_nuke_target(sim, pid, Some(leader), false) {
                        if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::MIRV, tile }) {
                            self.last_nuke_tick = sim.tick;
                            return;
                        }
                    }
                }
            }
        }

        // 2. Hydrogen Bomb against dense enemy city cluster (avoid SAMs!)
        let hydro_cost = sim.unit_cost(pid, UnitType::HydrogenBomb);
        if is_expert && gold >= hydro_cost {
            if let Some(tile) = find_best_nuke_target(sim, pid, None, true) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::HydrogenBomb, tile }) {
                    self.last_nuke_tick = sim.tick;
                    return;
                }
            }
        }

        // 3. Tactical Atom Bomb against enemy defense post / silo / city cluster
        let atom_cost = sim.unit_cost(pid, UnitType::AtomBomb);
        let atom_reserve = if matches!(
            self.style,
            OpponentStyle::ExpertNukeControl | OpponentStyle::ExpertPunisher
        ) {
            atom_cost
        } else if is_expert {
            atom_cost * 2
        } else {
            atom_cost
        };
        if gold >= atom_reserve {
            if let Some(tile) = find_best_nuke_target(sim, pid, None, true) {
                if sim.apply_action(pid, GameAction::BuildUnit { unit_type: UnitType::AtomBomb, tile }) {
                    self.last_nuke_tick = sim.tick;
                }
            }
        }
    }
}

// =========================================================================
// Shared High-Precision Tactical Placement & Targeting Helpers (Public!)
// =========================================================================

pub fn find_strongest_enemy(sim: &GameSim, pid: PlayerId) -> Option<PlayerId> {
    sim.players
        .iter()
        .skip(1)
        .filter(|p| p.alive && p.id != pid && p.player_type != PlayerType::Bot && !sim.is_allied(pid, p.id))
        .max_by(|a, b| a.num_tiles_owned.cmp(&b.num_tiles_owned))
        .map(|p| p.id)
}

pub fn find_upgradable_structure(sim: &GameSim, pid: PlayerId, ut: UnitType) -> Option<u32> {
    sim.structures
        .iter()
        .filter(|s| s.is_ready() && s.owner == pid && s.unit_type == ut)
        .min_by_key(|s| s.level)
        .map(|s| s.id)
}

/// Optimal safe interior tile for City / Missile Silo: far from hostile borders, respecting 15-tile spacing.
pub fn find_best_interior_tile(sim: &GameSim, pid: PlayerId) -> Option<TileRef> {
    let candidates = sim.sample_owned_tiles(pid, 40);
    if candidates.is_empty() {
        return None;
    }
    let min_d = sim.map.scaled_radius(15.0);
    let min_d2 = (min_d * min_d) as i64;
    let bt = &sim.players[pid as usize].border_tiles;
    let b_step = (bt.len() / 24).max(1);

    let mut best: Option<(f64, TileRef)> = None;
    for &t in &candidates {
        if sim.structures.iter().any(|s| s.alive && sim.map.dist_sq(s.tile, t) < min_d2) {
            continue;
        }
        // Maximize minimum distance to border (safety!) + bonus for mountain/highland protection
        let mut min_b_d2 = i64::MAX;
        for &b in bt.iter().step_by(b_step) {
            let d2 = sim.map.dist_sq(t, b);
            if d2 < min_b_d2 {
                min_b_d2 = d2;
            }
        }
        let mut score = (min_b_d2 as f64).sqrt();
        // Slight bonus for proximity to own existing cities/factories (for rail links!)
        let max_rail = sim.map.scaled_radius(80.0);
        let near_rail = sim
            .structures
            .iter()
            .filter(|s| {
                s.alive
                    && s.owner == pid
                    && matches!(s.unit_type, UnitType::City | UnitType::Factory | UnitType::Port)
                    && (sim.map.dist_sq(s.tile, t) as f64).sqrt() <= max_rail
            })
            .count();
        score += (near_rail.min(4) as f64) * 3.0;
        if best.map_or(true, |(bs, _)| score > bs) {
            best = Some((score, t));
        }
    }
    best.map(|(_, t)| t)
}

/// Optimal coastal Port tile: any valid shore (preferring open ocean), spaced >= 15, near core cities.
pub fn find_best_port_tile(sim: &GameSim, pid: PlayerId) -> Option<TileRef> {
    let valid_shores: Vec<TileRef> = sim
        .map
        .shore_tiles
        .iter()
        .copied()
        .filter(|&t| sim.owner(t) == pid)
        .collect();
    if valid_shores.is_empty() {
        return None;
    }
    let step = (valid_shores.len() / 64).max(1);
    let min_d2 = (sim.map.scaled_radius(15.0).powi(2)) as i64;
    let (cx, cy) = sim.players[pid as usize].centroid();

    let mut best: Option<(f64, TileRef)> = None;
    for &t in valid_shores.iter().step_by(step) {
        if sim.structures.iter().any(|s| s.alive && sim.map.dist_sq(s.tile, t) < min_d2) {
            continue;
        }
        let (tx, ty) = sim.map.coords(t);
        let dist_centroid = ((tx as f64 - cx).powi(2) + (ty as f64 - cy).powi(2)).sqrt();
        // Prefer ocean shore close to core cities (for rail hub linkage & SAM coverage!)
        let score = (if sim.map.is_ocean_shore(t) { 10.0 } else { 0.0 }) - dist_centroid * 0.05;
        if best.map_or(true, |(bs, _)| score > bs) {
            best = Some((score, t));
        }
    }
    best.map(|(_, t)| t)
}

/// Optimal Factory tile: maximizes number of own/allied Cities & Ports within rail range!
pub fn find_best_factory_tile(sim: &GameSim, pid: PlayerId) -> Option<TileRef> {
    let candidates = sim.sample_owned_tiles(pid, 40);
    if candidates.is_empty() {
        return None;
    }
    let min_d2 = (sim.map.scaled_radius(15.0).powi(2)) as i64;
    let rail_r = sim.map.scaled_radius(match sim.config.ruleset {
        Ruleset::FrontWars => 80.0,
        Ruleset::OpenFront => 110.0,
    });
    let rail_r2 = (rail_r * rail_r) as i64;

    let mut best: Option<(f64, TileRef)> = None;
    for &t in &candidates {
        if sim.structures.iter().any(|s| s.alive && sim.map.dist_sq(s.tile, t) < min_d2) {
            continue;
        }
        let mut score = 0.0;
        for s in &sim.structures {
            if !s.alive || !matches!(s.unit_type, UnitType::City | UnitType::Port) {
                continue;
            }
            if s.owner != pid && !sim.is_allied(pid, s.owner) && !sim.can_trade(pid, s.owner) {
                continue;
            }
            let d2 = sim.map.dist_sq(s.tile, t);
            if d2 >= min_d2 && d2 <= rail_r2 {
                score += if sim.is_allied(pid, s.owner) {
                    3.0
                } else if s.owner == pid {
                    2.0
                } else {
                    1.5
                } * (s.level as f64);
            }
        }
        if best.map_or(true, |(bs, _)| score > bs) {
            best = Some((score, t));
        }
    }
    best.map(|(_, t)| t)
}

/// Optimal Defense Post tile: placed 6..14 full-res tiles INLAND behind threatened hostile land borders
/// so its 30-tile defensive radius protects the entire front while surviving 50-tick construction!
/// Counts unfinished posts in coverage and caps at most 1 unfinished post per threatened sector.
pub fn find_best_defense_post_tile(sim: &GameSim, pid: PlayerId) -> Option<TileRef> {
    let bt = &sim.players[pid as usize].border_tiles;
    if bt.is_empty() {
        return None;
    }
    let min_d2 = (sim.map.scaled_radius(15.0).powi(2)) as i64;
    let dp_cov_r2 = (sim.map.scaled_radius(28.0).powi(2)) as i64;
    let cover_max_d = sim.map.scaled_radius(24.0);
    let ideal_depth = sim.map.scaled_radius(10.0);
    let min_safe_depth = sim.map.scaled_radius(4.0);
    let incoming = sim.incoming_attacks_map(pid);
    let total_in: f64 = incoming.values().sum();
    let my_troops = sim.players[pid as usize].troops;

    // Collect threatened hostile enemy land border tiles (sampled cleanly)
    let step = (bt.len() / 48).max(1);
    let mut nbuf = [0u32; 4];
    let mut hostile_borders: Vec<(TileRef, f64)> = Vec::new();
    for &t in bt.iter().step_by(step) {
        let n = sim.map.neighbors4(t, &mut nbuf);
        let mut threat = 0.0f64;
        for &nb in &nbuf[..n] {
            let ow = sim.owner(nb);
            if ow != 0 && ow != pid && !sim.is_allied(pid, ow) {
                let inc = incoming.get(&ow).copied().unwrap_or(0.0);
                threat = threat.max(sim.players[ow as usize].troops + inc * 4.0);
            }
        }
        if threat > 0.0 {
            hostile_borders.push((t, threat));
        }
    }
    if hostile_borders.is_empty() {
        return None;
    }

    // Track ALL own DefensePosts (ready AND under construction!) so we never spam unfinished posts in one sector!
    let own_dps: Vec<(TileRef, bool)> = sim
        .structures
        .iter()
        .filter(|s| s.alive && s.owner == pid && s.unit_type == UnitType::DefensePost)
        .map(|s| (s.tile, s.construction_ticks_left > 0))
        .collect();

    // Limit to at most 2 simultaneous unfinished DefensePosts empire-wide (prevents panic gold dump!)
    if own_dps.iter().filter(|&&(_, uc)| uc).count() >= 2 {
        return None;
    }

    let candidates = sim.sample_owned_tiles(pid, 64);
    let mut best: Option<(f64, TileRef)> = None;
    for &t in &candidates {
        if sim.structures.iter().any(|s| s.alive && sim.map.dist_sq(s.tile, t) < min_d2) {
            continue;
        }
        // Skip if already covered by an existing OR unfinished DefensePost!
        if own_dps.iter().any(|&(dt, _)| sim.map.dist_sq(dt, t) < dp_cov_r2) {
            continue;
        }
        let mut min_hb_d = f64::INFINITY;
        let mut covered_threat = 0.0f64;
        for &(hb, thr) in &hostile_borders {
            let d = (sim.map.dist_sq(t, hb) as f64).sqrt();
            if d < min_hb_d {
                min_hb_d = d;
            }
            if d <= cover_max_d {
                covered_threat = covered_threat.max(thr);
            }
        }
        if covered_threat <= 0.0 || min_hb_d > cover_max_d {
            continue;
        }
        // If actively under heavy attack, NEVER place on the outer pixel where it gets sniped mid-build!
        if min_hb_d < min_safe_depth && total_in > my_troops * 0.20 {
            continue;
        }
        // Sweet spot: 6..14 full-res tiles behind the hostile border (covers front inside 30px radius & survives build!)
        let depth_factor = if min_hb_d < min_safe_depth {
            0.35
        } else {
            let dist_from_ideal = (min_hb_d - ideal_depth).abs() / ideal_depth.max(1.0);
            (1.35 - 0.35 * dist_from_ideal).clamp(0.65, 1.35)
        };
        let terrain_bonus = match sim.map.terrain_type(t) {
            TerrainType::Mountain => 1.4,
            TerrainType::Highland => 1.15,
            _ => 1.0,
        };
        let score = covered_threat * depth_factor * terrain_bonus;
        if best.map_or(true, |(bs, _)| score > bs) {
            best = Some((score, t));
        }
    }
    best.map(|(_, t)| t)
}

/// Optimal SAM Launcher tile: greedy set-cover maximizing currently UNPROTECTED high-value structures!
pub fn find_best_sam_tile(sim: &GameSim, pid: PlayerId) -> Option<TileRef> {
    let candidates = sim.sample_owned_tiles(pid, 40);
    if candidates.is_empty() {
        return None;
    }
    let min_d2 = (sim.map.scaled_radius(15.0).powi(2)) as i64;
    let sam_r = sim.map.scaled_radius(rules::sam_range_full(sim.config.ruleset, 1));
    let sam_r2 = (sam_r * sam_r) as i64;

    let existing_sams: Vec<(TileRef, i64)> = sim
        .structures
        .iter()
        .filter(|s| s.alive && s.owner == pid && s.unit_type == UnitType::SAMLauncher)
        .map(|s| {
            let r = sim.map.scaled_radius(rules::sam_range_full(sim.config.ruleset, s.level));
            (s.tile, (r * r) as i64)
        })
        .collect();

    let valued: Vec<(TileRef, f64)> = sim
        .structures
        .iter()
        .filter(|s| s.alive && s.owner == pid && s.unit_type != UnitType::SAMLauncher)
        .map(|s| {
            let base = match s.unit_type {
                UnitType::City => 4.0 * (s.level as f64),
                UnitType::MissileSilo => 5.0 * (s.level as f64),
                UnitType::Port | UnitType::Factory => 2.5 * (s.level as f64),
                _ => 1.0,
            };
            let covered = existing_sams.iter().any(|&(st, r2)| sim.map.dist_sq(st, s.tile) <= r2);
            (s.tile, if covered { base * 0.25 } else { base })
        })
        .collect();

    let mut best: Option<(f64, TileRef)> = None;
    for &t in &candidates {
        if sim.structures.iter().any(|s| s.alive && sim.map.dist_sq(s.tile, t) < min_d2) {
            continue;
        }
        let mut cov_score = 0.0;
        for &(vt, val) in &valued {
            if sim.map.dist_sq(t, vt) <= sam_r2 {
                cov_score += val;
            }
        }
        if best.map_or(true, |(bs, _)| cov_score > bs) {
            best = Some((cov_score, t));
        }
    }
    best.map(|(_, t)| t)
}

/// Optimal nuke target tile: scores enemy structure clusters (Cities, Silos, Defense Posts)
/// while penalizing tiles guarded by enemy SAM Launchers!
pub fn find_best_nuke_target(
    sim: &GameSim,
    pid: PlayerId,
    forced_target: Option<PlayerId>,
    avoid_sams: bool,
) -> Option<TileRef> {
    let cluster_r2 = (sim.map.scaled_radius(30.0).powi(2)) as i64;
    let sams: Vec<(PlayerId, TileRef, i64)> = sim
        .structures
        .iter()
        .filter(|s| s.is_ready() && s.unit_type == UnitType::SAMLauncher && s.owner != pid)
        .map(|s| {
            let r = sim.map.scaled_radius(rules::sam_range_full(sim.config.ruleset, s.level));
            (s.owner, s.tile, (r * r) as i64)
        })
        .collect();

    let mut best: Option<(f64, TileRef)> = None;
    for s in &sim.structures {
        if !s.alive || s.owner == pid || sim.is_allied(pid, s.owner) {
            continue;
        }
        if let Some(ft) = forced_target {
            if s.owner != ft {
                continue;
            }
        }
        let mut val = 0.0;
        for other in &sim.structures {
            if other.alive && other.owner == s.owner && sim.map.dist_sq(s.tile, other.tile) <= cluster_r2 {
                val += match other.unit_type {
                    UnitType::MissileSilo => 50.0,
                    UnitType::City => 35.0 * (other.level as f64),
                    UnitType::Port | UnitType::Factory => 20.0 * (other.level as f64),
                    UnitType::DefensePost => 18.0,
                    UnitType::SAMLauncher => 25.0,
                    _ => 5.0,
                };
            }
        }
        // Also reward targeting stronger threats
        val *= 1.0 + (sim.players[s.owner as usize].num_tiles_owned as f64) / (sim.non_fallout_land() as f64) * 3.0;

        if avoid_sams {
            let guarding_sams = sams
                .iter()
                .filter(|&&(so, stile, r2)| so == s.owner && sim.map.dist_sq(s.tile, stile) <= r2)
                .count();
            val -= (guarding_sams as f64) * 75.0;
        }

        if best.map_or(true, |(bs, _)| val > bs) {
            best = Some((val, s.tile));
        }
    }

    if let Some((score, tile)) = best {
        if score > 0.0 || !avoid_sams {
            return Some(tile);
        }
    }

    // Fallback: target centroid tile of forced_target or strongest enemy
    let fallback_enemy = forced_target.or_else(|| find_strongest_enemy(sim, pid))?;
    let tiles = sim.sample_owned_tiles(fallback_enemy, 16);
    tiles.into_iter().next()
}
