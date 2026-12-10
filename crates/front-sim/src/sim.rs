use crate::map::GameMap;
use crate::rules;
use crate::types::*;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

pub const OWNER_MASK: u16 = 0x0FFF;
pub const FALLOUT_BIT: u16 = 1 << 13;

pub struct GameSim {
    pub map: Arc<GameMap>,
    pub config: SimConfig,
    pub tick: Tick,
    pub spawn_phase_active: bool,
    pub start_tick: Tick,
    pub done: bool,
    pub winner: Option<PlayerId>,
    /// True ONLY when `winner` crossed the real ruleset land threshold (72% FrontWars / 80% OpenFront)
    /// or eliminated every single opponent on the map (not a timeout #1 or sole-non-bot shortcut).
    pub won_by_threshold: bool,

    /// Per-tile mutable state: bits 0..11 owner PlayerId (0 = Terra Nullius), bit 13 fallout
    pub tile_state: Vec<u16>,
    pub num_fallout_tiles: u32,

    /// Players indexed by `id` (index 0 is dummy Terra Nullius slot; players are 1..=N)
    pub players: Vec<PlayerState>,
    pub structures: Vec<StructureUnit>,
    pub warships: Vec<WarshipUnit>,
    pub boats: Vec<TransportBoat>,
    pub trade_ships: Vec<TradeShip>,
    pub nukes: Vec<InFlightNuke>,
    pub attacks: Vec<ActiveAttack>,
    pub alliances: Vec<Alliance>,
    pub alliance_requests: Vec<AllianceRequest>,

    pub mirvs_launched: u32,
    pub next_unit_id: u32,
    pub next_attack_id: u32,
    pub rng: ChaCha8Rng,

    /// Reusable flood-fill scratch buffer for 20-tick enclave annexation (zero per-call alloc)
    scratch_gen: u32,
    scratch_visited: Vec<u32>,
    scratch_queue: VecDeque<TileRef>,
}

impl GameSim {
    pub fn new(map: Arc<GameMap>, config: SimConfig) -> Self {
        let len = map.len();
        let rng = ChaCha8Rng::seed_from_u64(config.seed);
        // Index 0 placeholder for Terra Nullius
        let tn = PlayerState::new(0, "TerraNullius".to_string(), PlayerType::Bot, PlayerBuffs::default());
        Self {
            map,
            config,
            tick: 0,
            spawn_phase_active: true,
            start_tick: 0,
            done: false,
            winner: None,
            won_by_threshold: false,
            tile_state: vec![0u16; len],
            num_fallout_tiles: 0,
            players: vec![tn],
            structures: Vec::new(),
            warships: Vec::new(),
            boats: Vec::new(),
            trade_ships: Vec::new(),
            nukes: Vec::new(),
            attacks: Vec::new(),
            alliances: Vec::new(),
            alliance_requests: Vec::new(),
            mirvs_launched: 0,
            next_unit_id: 1,
            next_attack_id: 1,
            rng,
            scratch_gen: 1,
            scratch_visited: vec![0u32; len],
            scratch_queue: VecDeque::with_capacity(2048),
        }
    }

    pub fn add_player(
        &mut self,
        name: impl Into<String>,
        player_type: PlayerType,
        buffs: PlayerBuffs,
    ) -> PlayerId {
        let id = self.players.len() as PlayerId;
        let mut p = PlayerState::new(id, name.into(), player_type, buffs);
        p.gold = if player_type == PlayerType::Bot {
            0
        } else {
            self.config.starting_gold.saturating_add(buffs.starting_gold_bonus)
        };
        p.troops = rules::start_manpower(
            self.config.ruleset,
            self.config.difficulty,
            player_type,
            p.nation_strength,
        );
        self.players.push(p);
        id
    }

    pub fn num_players(&self) -> usize {
        self.players.len().saturating_sub(1)
    }

    #[inline]
    pub fn owner(&self, tile: TileRef) -> PlayerId {
        self.tile_state[tile as usize] & OWNER_MASK
    }

    #[inline]
    pub fn has_fallout(&self, tile: TileRef) -> bool {
        (self.tile_state[tile as usize] & FALLOUT_BIT) != 0
    }

    #[inline]
    pub fn non_fallout_land(&self) -> u32 {
        self.map.num_land_tiles.saturating_sub(self.num_fallout_tiles).max(1)
    }

    pub fn is_allied(&self, a: PlayerId, b: PlayerId) -> bool {
        if a == b || a == 0 || b == 0 {
            return false;
        }
        if (a as usize) < self.players.len() && self.players[a as usize].live_friendly_ids.contains(&b) {
            return true;
        }
        self.alliances
            .iter()
            .any(|al| (al.a == a && al.b == b) || (al.a == b && al.b == a))
    }

    pub fn can_trade(&self, a: PlayerId, b: PlayerId) -> bool {
        if a == 0 || b == 0 || a == b {
            return false;
        }
        !self.players[a as usize].embargoes.contains_key(&b)
            && !self.players[b as usize].embargoes.contains_key(&a)
    }

    pub fn completed_city_levels(&self, pid: PlayerId) -> u32 {
        self.structures
            .iter()
            .filter(|s| s.alive && s.owner == pid && s.unit_type == UnitType::City && !s.is_under_construction())
            .map(|s| s.level as u32)
            .sum()
    }

    pub fn max_troops(&self, pid: PlayerId) -> f64 {
        if let Some(mt) = self.players[pid as usize].live_max_troops {
            return mt;
        }
        let cities = self.completed_city_levels(pid);
        rules::max_troops(
            self.config.ruleset,
            self.config.difficulty,
            &self.players[pid as usize],
            cities,
            self.map.area_scale,
        )
    }

    pub fn unit_cost(&self, pid: PlayerId, ut: UnitType) -> u64 {
        rules::unit_cost(
            self.config.ruleset,
            &self.players[pid as usize],
            ut,
            self.mirvs_launched,
        )
    }

    /// Gather circular spawn footprint around `center` (Euclidean radius 4 scaled by map linear_scale).
    pub fn get_spawn_tiles(&self, center: TileRef, require_all_valid: bool) -> Vec<TileRef> {
        if !self.map.is_valid(center) || !self.map.is_land(center) || self.owner(center) != 0 {
            return Vec::new();
        }
        let r = (4.0 * self.map.linear_scale).max(1.5);
        let r2 = r * r;
        let (cx, cy) = self.map.coords(center);
        let ir = r.ceil() as i32;
        let mut tiles = Vec::with_capacity(64);
        for dy in -ir..=ir {
            for dx in -ir..=ir {
                let fx = (dx as f64) + 0.5;
                let fy = (dy as f64) + 0.5;
                if fx * fx + fy * fy > r2 {
                    continue;
                }
                let nx = cx as i32 + dx;
                let ny = cy as i32 + dy;
                if nx < 0 || ny < 0 || nx >= self.map.width as i32 || ny >= self.map.height as i32 {
                    if require_all_valid {
                        return Vec::new();
                    }
                    continue;
                }
                let tr = self.map.tile_ref(nx as u32, ny as u32);
                if self.map.is_land(tr) && self.owner(tr) == 0 {
                    tiles.push(tr);
                } else if require_all_valid {
                    return Vec::new();
                }
            }
        }
        // Fallback: ensure at least the center tile is returned for very coarse maps
        if tiles.is_empty() && self.map.is_land(center) && self.owner(center) == 0 {
            tiles.push(center);
        }
        tiles
    }

    /// Spawn or relocate a player during spawn phase (or initial setup).
    pub fn spawn_player_at(&mut self, pid: PlayerId, center: TileRef) -> bool {
        if !self.spawn_phase_active && self.players[pid as usize].has_spawned {
            return false;
        }
        // Temporarily relinquish previous tiles if relocating
        let prev_tiles: Vec<TileRef> = if self.players[pid as usize].has_spawned {
            self.collect_player_tiles(pid)
        } else {
            Vec::new()
        };
        for &t in &prev_tiles {
            self.set_tile_owner(t, 0);
        }

        let spawn_tiles = self.get_spawn_tiles(center, false);
        if spawn_tiles.is_empty() {
            for &t in &prev_tiles {
                self.set_tile_owner(t, pid);
            }
            return false;
        }

        for &t in &spawn_tiles {
            self.set_tile_owner(t, pid);
        }

        let p = &mut self.players[pid as usize];
        p.alive = true;
        p.has_spawned = true;
        p.spawn_tile = Some(center);
        p.last_cluster_calc = self.tick + (pid as u32 % 20);
        true
    }

    /// Randomly spawn a player on an unoccupied passable land tile respecting min distance (~30 scaled).
    pub fn spawn_player_random(&mut self, pid: PlayerId) -> bool {
        if self.map.land_tiles.is_empty() {
            return false;
        }
        let min_dist = (30.0 * self.map.linear_scale).max(4.0) as u32;
        let existing_spawns: Vec<TileRef> = self
            .players
            .iter()
            .skip(1)
            .filter(|p| p.id != pid && p.has_spawned)
            .filter_map(|p| p.spawn_tile)
            .collect();

        for attempt in 0..800 {
            let idx = self.rng.gen_range(0..self.map.land_tiles.len());
            let tile = self.map.land_tiles[idx];
            if self.owner(tile) != 0 {
                continue;
            }
            if attempt < 550 {
                // Prefer non-mountain open tiles away from other players
                if self.map.terrain_type(tile) == TerrainType::Mountain && attempt < 300 {
                    continue;
                }
                let too_close = existing_spawns
                    .iter()
                    .any(|&s| self.map.manhattan_dist(tile, s) < min_dist);
                if too_close {
                    continue;
                }
            }
            if self.spawn_player_at(pid, tile) {
                return true;
            }
        }
        // Final deterministic sweep
        for idx in 0..self.map.land_tiles.len() {
            let tile = self.map.land_tiles[idx];
            if self.owner(tile) == 0 && self.spawn_player_at(pid, tile) {
                return true;
            }
        }
        false
    }

    pub fn end_spawn_phase(&mut self) {
        if self.spawn_phase_active {
            // Ensure every unspawned player gets a random spawn
            let unspawned: Vec<PlayerId> = self
                .players
                .iter()
                .skip(1)
                .filter(|p| !p.has_spawned)
                .map(|p| p.id)
                .collect();
            for pid in unspawned {
                self.spawn_player_random(pid);
            }
            self.spawn_phase_active = false;
            self.start_tick = self.tick;
        }
    }

    pub fn collect_player_tiles(&self, pid: PlayerId) -> Vec<TileRef> {
        let mut out = Vec::with_capacity(self.players[pid as usize].num_tiles_owned as usize);
        for (i, &st) in self.tile_state.iter().enumerate() {
            if (st & OWNER_MASK) == pid {
                out.push(i as TileRef);
            }
        }
        out
    }

    /// Core tile ownership mutation: updates counts, centroid, bounding box, and border_tiles incrementally!
    pub fn set_tile_owner(&mut self, tile: TileRef, new_owner: PlayerId) {
        let idx = tile as usize;
        let old_owner = self.tile_state[idx] & OWNER_MASK;
        if old_owner == new_owner {
            return;
        }
        let (tx, ty) = self.map.coords(tile);
        // Clear fallout on reconquest (matching FrontWars GameImpl.ts:518 & OpenFrontIO GameImpl.ts:1140)
        if new_owner != 0 && (self.tile_state[idx] & FALLOUT_BIT) != 0 {
            self.tile_state[idx] &= !FALLOUT_BIT;
            self.num_fallout_tiles = self.num_fallout_tiles.saturating_sub(1);
        }
        self.tile_state[idx] = (self.tile_state[idx] & !OWNER_MASK) | (new_owner & OWNER_MASK);

        if old_owner != 0 {
            let op = &mut self.players[old_owner as usize];
            op.num_tiles_owned = op.num_tiles_owned.saturating_sub(1);
            op.sum_x = op.sum_x.saturating_sub(tx as u64);
            op.sum_y = op.sum_y.saturating_sub(ty as u64);
            op.last_tile_change = self.tick;
            op.remove_border_tile(tile);
        }

        if new_owner != 0 {
            let np = &mut self.players[new_owner as usize];
            np.num_tiles_owned += 1;
            np.sum_x += tx as u64;
            np.sum_y += ty as u64;
            np.min_x = np.min_x.min(tx);
            np.max_x = np.max_x.max(tx);
            np.min_y = np.min_y.min(ty);
            np.max_y = np.max_y.max(ty);
            np.last_tile_change = self.tick;
            np.total_tiles_conquered += 1;
        }

        // Update border status for `tile` and its 4 neighbors
        self.update_border_status(tile);
        let mut buf = [0u32; 4];
        let n = self.map.neighbors4(tile, &mut buf);
        for &nb in &buf[..n] {
            self.update_border_status(nb);
        }
    }

    /// Apply an incremental canonical live-engine tile update (owner + fallout bit) in O(1)!
    pub fn apply_live_tile_delta(&mut self, tile: TileRef, new_owner: PlayerId, has_fallout: bool) {
        let idx = tile as usize;
        if idx >= self.tile_state.len() {
            return;
        }
        self.set_tile_owner(tile, new_owner);
        let cur_fallout = (self.tile_state[idx] & FALLOUT_BIT) != 0;
        if has_fallout && !cur_fallout {
            self.tile_state[idx] |= FALLOUT_BIT;
            self.num_fallout_tiles += 1;
        } else if !has_fallout && cur_fallout {
            self.tile_state[idx] &= !FALLOUT_BIT;
            self.num_fallout_tiles = self.num_fallout_tiles.saturating_sub(1);
        }
    }

    #[inline]
    fn update_border_status(&mut self, tile: TileRef) {
        let owner = self.owner(tile);
        if owner == 0 || !self.map.is_land(tile) {
            return;
        }
        let mut buf = [0u32; 4];
        let n = self.map.neighbors4(tile, &mut buf);
        let mut is_border = false;
        for &nb in &buf[..n] {
            if self.map.is_land(nb) && self.owner(nb) != owner {
                is_border = true;
                break;
            }
        }
        if is_border {
            self.players[owner as usize].add_border_tile(tile);
        } else {
            self.players[owner as usize].remove_border_tile(tile);
        }
    }

    /// Apply a player action (intent) immediately into the simulation state.
    pub fn apply_action(&mut self, pid: PlayerId, action: GameAction) -> bool {
        if self.done || pid == 0 || (pid as usize) >= self.players.len() {
            return false;
        }
        match action {
            GameAction::Spawn { tile } => {
                if !self.spawn_phase_active {
                    return false;
                }
                self.spawn_player_at(pid, tile)
            }
            GameAction::Attack { target, troops } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                self.start_land_attack(pid, target, troops, None, true)
            }
            GameAction::CancelAttack { target } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                let mut ordered = false;
                for atk in &mut self.attacks {
                    if atk.active && atk.attacker == pid && atk.target == target && !atk.retreating {
                        atk.retreating = true;
                        atk.retreat_execute_tick = Some(self.tick + rules::RETREAT_DELAY_TICKS);
                        ordered = true;
                    }
                }
                ordered
            }
            GameAction::BoatAttack { dst_tile, troops } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                self.launch_transport_boat(pid, dst_tile, troops)
            }
            GameAction::BuildUnit { unit_type, tile } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                self.build_unit(pid, unit_type, tile)
            }
            GameAction::UpgradeStructure { unit_id } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                self.upgrade_structure(pid, unit_id)
            }
            GameAction::MoveWarship { unit_id, tile } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                if !self.map.is_valid(tile) || !self.map.is_water(tile) {
                    return false;
                }
                if let Some(ws) = self.warships.iter_mut().find(|w| w.alive && w.id == unit_id && w.owner == pid) {
                    ws.patrol_tile = tile;
                    ws.retreating_to_port = None;
                    ws.manual_override_until = self.tick + 50;
                    true
                } else {
                    false
                }
            }
            GameAction::AllianceRequest { target } => {
                if self.spawn_phase_active || self.config.disable_alliances || !self.players[pid as usize].alive {
                    return false;
                }
                self.handle_alliance_request(pid, target)
            }
            GameAction::AllianceReject { requestor } => {
                let before = self.alliance_requests.len();
                self.alliance_requests.retain(|r| !(r.from == requestor && r.to == pid));
                self.alliance_requests.len() < before
            }
            GameAction::BreakAlliance { target } => {
                if self.spawn_phase_active || !self.players[pid as usize].alive {
                    return false;
                }
                self.break_alliance(pid, target)
            }
            GameAction::Embargo { target, start } => {
                if target == 0 || target == pid || (target as usize) >= self.players.len() {
                    return false;
                }
                if start {
                    self.players[pid as usize].embargoes.insert(target, None);
                } else {
                    self.players[pid as usize].embargoes.remove(&target);
                }
                true
            }
            GameAction::DonateGold { recipient, amount } => {
                if !self.is_allied(pid, recipient)
                    || self.tick < self.players[pid as usize].last_donate_tick + 100
                {
                    return false;
                }
                let send = amount.min(self.players[pid as usize].gold);
                if send == 0 {
                    return false;
                }
                self.players[pid as usize].gold -= send;
                self.players[pid as usize].last_donate_tick = self.tick;
                self.players[recipient as usize].gold += send;
                true
            }
            GameAction::DonateTroops { recipient, amount } => {
                if !self.is_allied(pid, recipient)
                    || self.tick < self.players[pid as usize].last_donate_tick + 100
                {
                    return false;
                }
                let rec_max = self.max_troops(recipient);
                let rec_room = (rec_max - self.players[recipient as usize].troops).max(0.0);
                let send = (amount as f64)
                    .min(self.players[pid as usize].troops)
                    .min(rec_room)
                    .floor();
                if send <= 0.0 {
                    return false;
                }
                self.players[pid as usize].troops -= send;
                self.players[pid as usize].last_donate_tick = self.tick;
                self.players[recipient as usize].troops += send;
                self.players[recipient as usize].update_relation(pid, 50.0);
                true
            }
        }
    }

    fn can_attack_player(&self, attacker: PlayerId, defender: PlayerId) -> bool {
        if defender == 0 {
            return true;
        }
        if attacker == defender || !self.players[defender as usize].alive {
            return false;
        }
        // Live authoritative spawn-immunity check if populated by canonical engine
        if let Some(immune) = self.players[defender as usize].live_spawn_immune {
            if immune && self.players[attacker as usize].player_type == PlayerType::Human {
                return false;
            }
        } else if self.tick < self.start_tick + rules::SPAWN_IMMUNITY_TICKS {
            // Spawn immunity (50 ticks post spawn phase):
            // Both OpenFront & our FrontWars server allow Humans to attack Bots (`isSpawnImmune(Bot) == false`)
            if self.players[attacker as usize].player_type == PlayerType::Human
                && self.players[defender as usize].player_type != PlayerType::Bot
            {
                return false;
            }
        }
        // Both OpenFrontIO and our FrontWars server require explicit `BreakAlliance` BEFORE attacking an ally!
        if self.is_allied(attacker, defender) {
            return false;
        }
        true
    }

    fn start_land_attack(
        &mut self,
        attacker: PlayerId,
        target: PlayerId,
        requested_troops: u64,
        source_tile: Option<TileRef>,
        remove_troops: bool,
    ) -> bool {
        if target != 0 && !self.can_attack_player(attacker, target) {
            return false;
        }
        // FrontWars allows attacking an ally, breaking alliance immediately
        if target != 0 && self.is_allied(attacker, target) {
            self.break_alliance(attacker, target);
        }

        let troops_to_send = if remove_troops {
            let avail = self.players[attacker as usize].troops.floor();
            let take = (requested_troops as f64).min(avail).floor();
            if take < 1.0 {
                return false;
            }
            self.players[attacker as usize].troops -= take;
            take
        } else {
            (requested_troops as f64).floor()
        };

        if troops_to_send < 1.0 {
            return false;
        }

        // Embargo (preserving permanent embargoes!) & reject alliance requests on PvP attack
        if target != 0 {
            if self.players[attacker as usize].player_type != PlayerType::Bot
                && self.players[target as usize].player_type != PlayerType::Bot
            {
                let cur_emb = self.players[target as usize].embargoes.get(&attacker).copied();
                if !matches!(cur_emb, Some(None)) {
                    self.players[target as usize]
                        .embargoes
                        .insert(attacker, Some(self.tick + rules::TEMP_EMBARGO_DURATION));
                }
                self.alliance_requests
                    .retain(|r| !(r.from == target && r.to == attacker));
            }
            self.players[attacker as usize].attacks_sent += 1;

            // Relation drop (exact AttackExecution.ts:207 — retaliating against a Hostile attacker doesn't anger them on Med+)
            let is_retaliation_exempt = self.config.difficulty != Difficulty::Easy
                && self.players[attacker as usize].relation(target) <= -50.0;
            if !is_retaliation_exempt {
                let rel_drop = match self.config.ruleset {
                    Ruleset::FrontWars => -80.0,
                    Ruleset::OpenFront => match self.config.difficulty {
                        Difficulty::Easy => -60.0,
                        Difficulty::Medium => -70.0,
                        Difficulty::Hard => -80.0,
                        Difficulty::Impossible => -100.0,
                    },
                };
                self.players[target as usize].update_relation(attacker, rel_drop);
            }
        } else {
            self.players[attacker as usize].attacks_sent += 1;
        }

        // Cancel against opposing incoming attacks from `target`
        let mut remaining = troops_to_send;
        if target != 0 {
            for inc in &mut self.attacks {
                if inc.active && inc.attacker == target && inc.target == attacker {
                    if inc.troops > remaining {
                        inc.troops -= remaining;
                        return true;
                    } else {
                        remaining -= inc.troops;
                        inc.troops = 0.0;
                        inc.active = false;
                    }
                }
            }
        }
        if remaining < 1.0 {
            return true;
        }

        // Merge with existing outgoing attacks (including retreating & boat-landing attacks!) to same target
        if source_tile.is_none() {
            let mut merged_idx: Option<usize> = None;
            let mut absorbed = 0.0f64;
            for (idx, a) in self.attacks.iter_mut().enumerate() {
                if a.active && a.attacker == attacker && a.target == target {
                    if !a.is_boat_landing && merged_idx.is_none() {
                        a.retreating = false;
                        a.retreat_execute_tick = None;
                        merged_idx = Some(idx);
                    } else {
                        absorbed += a.troops;
                        a.troops = 0.0;
                        a.active = false;
                    }
                }
            }
            if let Some(idx) = merged_idx {
                self.attacks[idx].troops += remaining + absorbed;
                return true;
            }
            remaining += absorbed;
        }

        // Build frontier priority heap
        let mut heap = BinaryHeap::new();
        let mut border_set = HashSet::new();
        if let Some(src) = source_tile {
            self.enqueue_attack_neighbors(src, attacker, target, &mut heap, &mut border_set);
        } else {
            let btiles = self.players[attacker as usize].border_tiles.clone();
            for t in btiles {
                self.enqueue_attack_neighbors(t, attacker, target, &mut heap, &mut border_set);
            }
        }

        if heap.is_empty() {
            // Refund immediately without max_t clamping (overcap decays smoothly via troop_increase_rate)
            self.players[attacker as usize].troops += remaining;
            return false;
        }

        let id = self.next_attack_id;
        self.next_attack_id += 1;
        self.attacks.push(ActiveAttack {
            id,
            attacker,
            target,
            troops: remaining,
            tick_credit: 0.0,
            is_boat_landing: source_tile.is_some(),
            retreating: false,
            retreat_execute_tick: None,
            active: true,
            heap,
            border_set,
        });
        true
    }

    fn enqueue_attack_neighbors(
        &mut self,
        from_tile: TileRef,
        attacker: PlayerId,
        target: PlayerId,
        heap: &mut BinaryHeap<HeapTile>,
        border_set: &mut HashSet<TileRef>,
    ) {
        let mut nbuf = [0u32; 4];
        let mut nbuf2 = [0u32; 4];
        let n = self.map.neighbors4(from_tile, &mut nbuf);
        let tick_f = self.tick as f64;
        for &nb in &nbuf[..n] {
            if !self.map.is_land(nb) || self.owner(nb) != target {
                continue;
            }
            // Always re-push into priority heap when a new adjacent tile is conquered so
            // pocket tiles (owned_by_me = 2, 3, 4) jump ahead naturally (duplicates skipped on pop)!
            border_set.insert(nb);
            let n2 = self.map.neighbors4(nb, &mut nbuf2);
            let mut owned_by_me = 0u32;
            for &nb2 in &nbuf2[..n2] {
                if self.owner(nb2) == attacker {
                    owned_by_me += 1;
                }
            }
            let mag = match self.map.terrain_type(nb) {
                TerrainType::Plains => 1.0,
                TerrainType::Highland => 1.5,
                TerrainType::Mountain => 2.0,
                _ => 1.0,
            };
            let jitter = self.rng.gen_range(0..7) as f64;
            let prio = (jitter + 10.0) * (1.0 - (owned_by_me as f64) * 0.5 + mag * 0.5) + tick_f;
            heap.push(HeapTile {
                priority: prio,
                tile: nb,
            });
        }
    }

    fn launch_transport_boat(&mut self, pid: PlayerId, dst_tile: TileRef, troops: u64) -> bool {
        if !self.map.is_valid(dst_tile) || !self.map.is_land(dst_tile) {
            return false;
        }
        let active_boats = self.boats.iter().filter(|b| b.alive && b.owner == pid).count();
        if active_boats >= rules::MAX_BOATS {
            return false;
        }
        let target = self.owner(dst_tile);
        if target == pid
            || (target != 0 && self.is_allied(pid, target))
            || !self.can_attack_player(pid, target)
        {
            return false;
        }
        // In OpenFront, launching a boat at a non-bot rejects pending alliance requests from target
        if self.config.ruleset == Ruleset::OpenFront
            && target != 0
            && self.players[target as usize].player_type != PlayerType::Bot
        {
            self.alliance_requests
                .retain(|r| !(r.from == target && r.to == pid));
        }

        // Find nearest shore tile near dst_tile (or dst_tile itself if shore)
        let landing = if self.map.is_shore(dst_tile) {
            dst_tile
        } else {
            // Find closest shore owned by target
            let mut best: Option<(i64, TileRef)> = None;
            for &sh in &self.map.shore_tiles {
                if self.owner(sh) == target {
                    let d2 = self.map.dist_sq(sh, dst_tile);
                    if best.map_or(true, |(bd, _)| d2 < bd) {
                        best = Some((d2, sh));
                    }
                }
            }
            match best {
                Some((_, t)) => t,
                None => return false,
            }
        };

        let (t_comps, t_cnt) = self.map.adjacent_water_comps(landing);
        if t_cnt == 0 {
            return false;
        }

        // Find closest owned shore tile sharing ANY water connected component with `landing`
        let mut best_src: Option<(i64, TileRef)> = None;
        for &sh in &self.map.shore_tiles {
            if self.owner(sh) == pid {
                let (s_comps, s_cnt) = self.map.adjacent_water_comps(sh);
                let shares = s_comps[..s_cnt].iter().any(|c| t_comps[..t_cnt].contains(c));
                if shares {
                    let d2 = self.map.dist_sq(sh, landing);
                    if best_src.map_or(true, |(bd, _)| d2 < bd) {
                        best_src = Some((d2, sh));
                    }
                }
            }
        }
        let Some((_, src_tile)) = best_src else {
            return false;
        };

        let avail = self.players[pid as usize].troops.floor() as u64;
        let send = troops.min(avail);
        if send < 1 {
            return false;
        }
        self.players[pid as usize].troops -= send as f64;
        self.players[pid as usize].attacks_sent += 1;

        // Travel ticks = virtual distance * 1.15 (accounting for water path curvature) / 1 tile/tick
        let raw_dist = (self.map.dist_sq(src_tile, landing) as f64).sqrt();
        let virtual_dist = self.map.to_virtual_dist(raw_dist);
        let total_ticks = (virtual_dist * 1.15).ceil().max(5.0) as u32;

        let id = self.next_unit_id;
        self.next_unit_id += 1;
        self.boats.push(TransportBoat {
            id,
            owner: pid,
            target,
            src_tile,
            dst_tile: landing,
            current_tile: src_tile,
            troops: send,
            ticks_remaining: total_ticks,
            total_ticks,
            retreating: false,
            alive: true,
        });
        true
    }

    fn structure_spacing_ok(&self, tile: TileRef) -> bool {
        let min_d = self.map.scaled_radius(15.0);
        let min_d2 = (min_d * min_d) as i64;
        !self
            .structures
            .iter()
            .any(|s| s.alive && self.map.dist_sq(s.tile, tile) < min_d2)
    }

    fn build_unit(&mut self, pid: PlayerId, ut: UnitType, tile: TileRef) -> bool {
        if !self.map.is_valid(tile) {
            return false;
        }
        let cost = self.unit_cost(pid, ut);
        if self.players[pid as usize].gold < cost {
            return false;
        }

        if ut.is_structure() {
            if !self.map.is_land(tile) || self.owner(tile) != pid {
                return false;
            }
            if ut == UnitType::Port {
                let valid_shore = match self.config.ruleset {
                    Ruleset::FrontWars => self.map.is_ocean_shore(tile),
                    Ruleset::OpenFront => self.map.is_shore(tile),
                };
                if !valid_shore {
                    return false;
                }
            }
            if !self.structure_spacing_ok(tile) {
                return false;
            }

            self.players[pid as usize].gold -= cost;
            *self.players[pid as usize].units_constructed.entry(ut).or_insert(0) += 1;
            *self.players[pid as usize].units_owned.entry(ut).or_insert(0) += 1;

            let id = self.next_unit_id;
            self.next_unit_id += 1;
            let build_ticks = rules::construction_duration(self.config.ruleset, ut, self.config.instant_build);
            self.structures.push(StructureUnit {
                id,
                owner: pid,
                unit_type: ut,
                tile,
                level: 1,
                construction_ticks_left: build_ticks,
                cooldown_queue: Vec::new(),
                trade_rejections: 0,
                last_train_tick: self.tick,
                upgrade_start_tick: None,
                upgrade_start_range: rules::sam_range_full(self.config.ruleset, 1),
                alive: true,
            });
            return true;
        }

        if ut == UnitType::Warship {
            // Exact OpenFrontIO PlayerImpl.warshipSpawn: `tile` MUST be water and share a water component
            // with an active ready Port!
            if !self.map.is_water(tile) {
                return false;
            }
            let target_wcomp = self.map.water_comp[tile as usize];
            if target_wcomp == 0 {
                return false;
            }
            let mut best_port: Option<(i64, TileRef)> = None;
            for s in &self.structures {
                if s.is_ready()
                    && s.owner == pid
                    && s.unit_type == UnitType::Port
                    && self.map.has_water_comp(s.tile, target_wcomp)
                {
                    let d2 = self.map.dist_sq(s.tile, tile);
                    if best_port.map_or(true, |(bd, _)| d2 < bd) {
                        best_port = Some((d2, s.tile));
                    }
                }
            }
            let Some((_, port_tile)) = best_port else {
                return false;
            };
            // Spawn in water neighbor adjacent to port on the exact same water component
            let mut nbuf = [0u32; 4];
            let nn = self.map.neighbors4(port_tile, &mut nbuf);
            let spawn_water = nbuf[..nn]
                .iter()
                .copied()
                .find(|&nb| self.map.is_water(nb) && self.map.water_comp[nb as usize] == target_wcomp)
                .unwrap_or(tile);
            let patrol = tile;
            self.players[pid as usize].gold -= cost;
            *self.players[pid as usize].units_constructed.entry(ut).or_insert(0) += 1;
            *self.players[pid as usize].units_owned.entry(ut).or_insert(0) += 1;
            let id = self.next_unit_id;
            self.next_unit_id += 1;
            self.warships.push(WarshipUnit {
                id,
                owner: pid,
                tile: spawn_water,
                patrol_tile: patrol,
                health: 1000,
                max_health: 1000,
                veterancy: 0,
                vet_points: 0,
                last_fire_tick: 0,
                retreating_to_port: None,
                manual_override_until: 0,
                alive: true,
            });
            return true;
        }

        if matches!(ut, UnitType::AtomBomb | UnitType::HydrogenBomb | UnitType::MIRV) {
            // OpenFront blocks nuke launches during spawn immunity
            if self.config.ruleset == Ruleset::OpenFront
                && self.tick < self.start_tick + rules::SPAWN_IMMUNITY_TICKS
            {
                return false;
            }
            // Atom/Hydro can target land or water (only reject Impassable); MIRV requires owned land!
            if self.map.terrain_type(tile) == TerrainType::Impassable {
                return false;
            }
            if ut == UnitType::MIRV && (!self.map.is_land(tile) || self.owner(tile) == 0) {
                return false;
            }
            // Need a ready MissileSilo not in cooldown
            let silo_cd = rules::silo_cooldown(self.config.ruleset);
            let tick_now = self.tick;
            let mut best_silo: Option<(i64, usize)> = None;
            for (idx, s) in self.structures.iter().enumerate() {
                if s.is_ready() && s.owner == pid && s.unit_type == UnitType::MissileSilo {
                    let active_cd = s
                        .cooldown_queue
                        .iter()
                        .filter(|&&lt| tick_now < lt + silo_cd)
                        .count();
                    if active_cd < s.level as usize {
                        let d2 = self.map.dist_sq(s.tile, tile);
                        if best_silo.map_or(true, |(bd, _)| d2 < bd) {
                            best_silo = Some((d2, idx));
                        }
                    }
                }
            }
            let Some((_, silo_idx)) = best_silo else {
                return false;
            };

            let src_tile = self.structures[silo_idx].tile;
            self.players[pid as usize].gold -= cost;
            self.players[pid as usize].nukes_launched += 1;

            if !(self.config.ruleset == Ruleset::FrontWars && ut == UnitType::MIRV) {
                self.structures[silo_idx].cooldown_queue.push(self.tick);
            }
            if ut == UnitType::MIRV {
                self.mirvs_launched += 1;
            }

            let target_player = self.owner(tile);
            // Break alliances with any ally whose tiles/structures overlap the blast threshold!
            if ut == UnitType::MIRV {
                if target_player != 0 && self.is_allied(pid, target_player) {
                    self.break_alliance(pid, target_player);
                }
            } else {
                let (inner_f, outer_f) = rules::nuke_magnitudes_full(ut);
                let inner2 = self.map.scaled_radius(inner_f).powi(2);
                let outer = self.map.scaled_radius(outer_f);
                let outer2 = outer * outer;
                let ir = outer.ceil() as i32;
                let (cx, cy) = self.map.coords(tile);
                let tile_w = 1.0 / self.map.area_scale;
                let mut ally_blast: HashMap<PlayerId, f64> = HashMap::new();
                for dy in -ir..=ir {
                    for dx in -ir..=ir {
                        let d2 = (dx * dx + dy * dy) as f64;
                        if d2 > outer2 {
                            continue;
                        }
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= self.map.width as i32 || ny >= self.map.height as i32 {
                            continue;
                        }
                        let t = self.map.tile_ref(nx as u32, ny as u32);
                        let ow = self.owner(t);
                        if ow != 0 && ow != pid && self.is_allied(pid, ow) {
                            let w = if self.config.ruleset == Ruleset::OpenFront && d2 > inner2 {
                                0.5 * tile_w
                            } else {
                                tile_w
                            };
                            *ally_blast.entry(ow).or_insert(0.0) += w;
                        }
                    }
                }
                let thresh = match (self.config.ruleset, ut) {
                    (Ruleset::FrontWars, _) => 100.0,
                    (Ruleset::OpenFront, UnitType::HydrogenBomb) => 1000.0,
                    (Ruleset::OpenFront, _) => 150.0,
                };
                let outer2_i64 = outer2.ceil() as i64;
                let mut to_break: Vec<PlayerId> = ally_blast
                    .into_iter()
                    .filter(|&(_, score)| score > thresh)
                    .map(|(a, _)| a)
                    .collect();
                if self.config.ruleset == Ruleset::OpenFront {
                    for s in &self.structures {
                        if s.alive
                            && s.owner != pid
                            && self.is_allied(pid, s.owner)
                            && self.map.dist_sq(tile, s.tile) <= outer2_i64
                            && !to_break.contains(&s.owner)
                        {
                            to_break.push(s.owner);
                        }
                    }
                }
                for al_id in to_break {
                    self.break_alliance(pid, al_id);
                }
            }
            if target_player != 0 && target_player != pid {
                self.players[target_player as usize].update_relation(pid, -100.0);
                if self.config.ruleset == Ruleset::OpenFront {
                    self.alliance_requests
                        .retain(|r| !(r.from == target_player && r.to == pid));
                }
            }

            let speed_full = rules::nuke_speed_full(self.config.ruleset, ut);
            let raw_dist = (self.map.dist_sq(src_tile, tile) as f64).sqrt();
            let virtual_dist = self.map.to_virtual_dist(raw_dist);
            let total_ticks = if ut == UnitType::MIRV && self.config.ruleset == Ruleset::OpenFront {
                (virtual_dist / speed_full).ceil().clamp(14.0, 90.0) as u32
            } else {
                (virtual_dist / speed_full).ceil().max(4.0) as u32
            };

            let id = self.next_unit_id;
            self.next_unit_id += 1;
            self.nukes.push(InFlightNuke {
                id,
                owner: pid,
                unit_type: ut,
                src_tile,
                dst_tile: tile,
                target_player,
                current_tile: src_tile,
                speed: speed_full,
                total_ticks,
                elapsed_ticks: 0,
                wait_ticks: 0,
                targeted_by_sam: false,
                alive: true,
            });
            return true;
        }

        false
    }

    fn upgrade_structure(&mut self, pid: PlayerId, unit_id: u32) -> bool {
        let Some(idx) = self
            .structures
            .iter()
            .position(|s| s.alive && s.id == unit_id && s.owner == pid && !s.is_under_construction())
        else {
            return false;
        };
        let ut = self.structures[idx].unit_type;
        if !ut.is_upgradable() {
            return false;
        }
        let cost = self.unit_cost(pid, ut);
        if self.players[pid as usize].gold < cost {
            return false;
        }
        self.players[pid as usize].gold -= cost;
        *self.players[pid as usize].units_constructed.entry(ut).or_insert(0) += 1;
        *self.players[pid as usize].units_owned.entry(ut).or_insert(0) += 1;

        let s = &mut self.structures[idx];
        let old_range = rules::dynamic_sam_range_full(self.config.ruleset, s, self.tick);
        s.level += 1;
        if matches!(ut, UnitType::MissileSilo | UnitType::SAMLauncher) {
            s.cooldown_queue.push(self.tick);
            if ut == UnitType::SAMLauncher {
                s.upgrade_start_tick = Some(self.tick);
                s.upgrade_start_range = old_range;
            }
        }
        true
    }

    fn handle_alliance_request(&mut self, from: PlayerId, to: PlayerId) -> bool {
        if from == to || to == 0 || (to as usize) >= self.players.len() || !self.players[to as usize].alive {
            return false;
        }
        if self.is_allied(from, to) {
            return false;
        }
        // Check if reciprocal request exists -> accept!
        if let Some(pos) = self
            .alliance_requests
            .iter()
            .position(|r| r.from == to && r.to == from)
        {
            self.alliance_requests.remove(pos);
            self.alliances.push(Alliance {
                a: from,
                b: to,
                created_at: self.tick,
                expires_at: self.tick + rules::ALLIANCE_DURATION,
            });
            // Only clear temporary embargoes on alliance (preserve permanent manual embargoes!)
            if matches!(self.players[from as usize].embargoes.get(&to), Some(Some(_))) {
                self.players[from as usize].embargoes.remove(&to);
            }
            if matches!(self.players[to as usize].embargoes.get(&from), Some(Some(_))) {
                self.players[to as usize].embargoes.remove(&from);
            }
            if self.config.ruleset == Ruleset::OpenFront {
                self.players[from as usize].update_relation(to, 100.0);
                self.players[to as usize].update_relation(from, 100.0);
                // Cancel mutual in-flight nukes between newly allied players
                for nk in &mut self.nukes {
                    if nk.alive
                        && ((nk.owner == from && nk.target_player == to)
                            || (nk.owner == to && nk.target_player == from))
                    {
                        nk.alive = false;
                    }
                }
            }
            return true;
        }

        // Check cooldown
        if let Some(&last) = self.players[from as usize].last_alliance_req_tick.get(&to) {
            if self.tick < last + rules::ALLIANCE_REQ_COOLDOWN {
                return false;
            }
        }
        self.players[from as usize].last_alliance_req_tick.insert(to, self.tick);
        self.alliance_requests.push(AllianceRequest {
            from,
            to,
            created_at: self.tick,
            expires_at: self.tick + rules::ALLIANCE_REQ_DURATION,
        });
        true
    }

    pub fn break_alliance(&mut self, breaker: PlayerId, other: PlayerId) -> bool {
        let before = self.alliances.len();
        self.alliances
            .retain(|al| !((al.a == breaker && al.b == other) || (al.a == other && al.b == breaker)));
        if self.alliances.len() < before {
            // Exempt breaking alliance with an already-traitor player from traitor penalty!
            if !self.players[other as usize].is_traitor(self.tick) {
                self.players[breaker as usize].traitor_until = self.tick + rules::TRAITOR_DURATION;
            }
            self.players[other as usize].update_relation(breaker, -100.0);
            // Global diplomatic reputation hit (-40) to other alive players
            let num_p = self.players.len();
            for pid in 1..num_p {
                let p_id = pid as PlayerId;
                if p_id != breaker && p_id != other && self.players[pid].alive {
                    self.players[pid].update_relation(breaker, -40.0);
                }
            }
            true
        } else {
            false
        }
    }

    /// Advance the entire game by exactly ONE deterministic tick (100ms game time).
    pub fn step_tick(&mut self) {
        if self.done {
            return;
        }
        self.tick += 1;

        if self.spawn_phase_active {
            if self.tick >= self.config.spawn_phase_ticks || self.config.fast_spawn_phase {
                self.end_spawn_phase();
            }
            return;
        }

        // 1. Players update (relations, structure capture, death, troop/gold growth, alliances, enclaves)
        self.tick_players();

        // 2. Active land attacks
        self.tick_attacks();

        // 3. Structures (construction progress, Ports -> trade ships, Factories -> trains, SAMs -> intercept)
        self.tick_structures();

        // 4. Naval (Transport boats, Trade ships, Warships)
        self.tick_boats();
        self.tick_trade_ships();
        self.tick_warships();

        // 5. In-flight nukes & MIRVs
        self.tick_nukes();

        // 6. Expire alliance requests
        let tick_now = self.tick;
        self.alliance_requests.retain(|r| r.expires_at > tick_now);

        // 7. Win check every 10 ticks + max_ticks cap
        if self.tick % 10 == 0 || self.tick >= self.config.max_ticks {
            self.check_win();
        }
    }

    fn tick_players(&mut self) {
        let tick_now = self.tick;

        // Expire alliances
        self.alliances.retain(|al| al.expires_at > tick_now);

        // Sync structure ownership with underlying tiles
        let mut structure_updates: Vec<(usize, PlayerId, PlayerId, UnitType, u16)> = Vec::new();
        for (idx, s) in self.structures.iter().enumerate() {
            if !s.alive {
                continue;
            }
            let tile_owner = self.owner(s.tile);
            if tile_owner != s.owner {
                structure_updates.push((idx, s.owner, tile_owner, s.unit_type, s.level));
            }
        }
        for (idx, old_owner, new_owner, ut, lvl) in structure_updates {
            if let Some(c) = self.players[old_owner as usize].units_owned.get_mut(&ut) {
                *c = c.saturating_sub(lvl as u32);
            }
            if new_owner == 0
                || (self.config.ruleset == Ruleset::OpenFront && ut == UnitType::DefensePost)
            {
                self.structures[idx].alive = false;
            } else {
                self.structures[idx].owner = new_owner;
                *self.players[new_owner as usize].units_owned.entry(ut).or_insert(0) += lvl as u32;
            }
        }

        // Per-player growth, death check, embargo expiry, and 20-tick enclave check
        let num_p = self.players.len();
        let mut enclave_candidates = Vec::new();
        for pid in 1..num_p {
            if !self.players[pid].alive {
                continue;
            }
            self.players[pid].decay_relations();

            if self.players[pid].num_tiles_owned == 0 {
                self.handle_player_death(pid as PlayerId);
                continue;
            }

            let max_t = self.max_troops(pid as PlayerId);
            let inc = rules::troop_increase_rate(
                self.config.ruleset,
                self.config.difficulty,
                &self.players[pid],
                max_t,
            );
            let gold_inc = rules::gold_addition_rate(
                self.config.ruleset,
                &self.players[pid],
                self.config.gold_multiplier,
            );

            let p = &mut self.players[pid];
            p.troops = (p.troops + inc).floor().max(0.0);
            p.gold = p.gold.saturating_add(gold_inc);
            p.total_gold_earned = p.total_gold_earned.saturating_add(gold_inc);
            p.embargoes.retain(|_, exp| exp.map_or(true, |t| tick_now < t));

            let small_thresh = ((100.0 * self.map.area_scale).ceil() as u32).max(5);
            if (tick_now.saturating_sub(p.last_cluster_calc) >= 20 || p.num_tiles_owned < small_thresh)
                && p.last_tile_change >= p.last_cluster_calc
            {
                p.last_cluster_calc = tick_now;
                enclave_candidates.push(pid as PlayerId);
            }
        }

        for pid in enclave_candidates {
            if self.players[pid as usize].alive && self.players[pid as usize].num_tiles_owned > 0 {
                self.annex_surrounded_clusters(pid);
            }
        }
    }

    fn handle_player_death(&mut self, pid: PlayerId) {
        if !self.players[pid as usize].alive {
            return;
        }
        let still_standing = self
            .players
            .iter()
            .skip(1)
            .filter(|p| p.alive && p.id != pid && p.player_type != PlayerType::Bot)
            .count() as u16;
        let p = &mut self.players[pid as usize];
        p.alive = false;
        p.gold = 0;
        p.troops = 0.0;
        p.death_tick = Some(self.tick);
        if p.finish_place.is_none() {
            p.finish_place = Some(still_standing + 1);
        }
        for s in &mut self.structures {
            if s.owner == pid {
                s.alive = false;
            }
        }
        for w in &mut self.warships {
            if w.owner == pid {
                w.alive = false;
            }
        }
        for b in &mut self.boats {
            if b.owner == pid {
                b.alive = false;
            }
        }
        for a in &mut self.attacks {
            if a.attacker == pid {
                a.active = false;
            }
        }
        self.alliances.retain(|al| al.a != pid && al.b != pid);
        self.alliance_requests.retain(|r| r.from != pid && r.to != pid);
    }

    fn sync_structures_for_owner(&mut self, old_owner: PlayerId) {
        let mut updates: Vec<(usize, PlayerId, UnitType, u16)> = Vec::new();
        for (idx, s) in self.structures.iter().enumerate() {
            if !s.alive || s.owner != old_owner {
                continue;
            }
            let new_owner = self.owner(s.tile);
            if new_owner != old_owner {
                updates.push((idx, new_owner, s.unit_type, s.level));
            }
        }
        for (idx, new_owner, ut, lvl) in updates {
            if let Some(c) = self.players[old_owner as usize].units_owned.get_mut(&ut) {
                *c = c.saturating_sub(lvl as u32);
            }
            if new_owner == 0
                || (self.config.ruleset == Ruleset::OpenFront && ut == UnitType::DefensePost)
            {
                self.structures[idx].alive = false;
            } else {
                self.structures[idx].owner = new_owner;
                *self.players[new_owner as usize].units_owned.entry(ut).or_insert(0) += lvl as u32;
            }
        }
    }

    fn conquer_player(&mut self, conqueror: PlayerId, conquered: PlayerId) {
        if !self.players[conquered as usize].alive || conqueror == 0 {
            return;
        }
        let loot = rules::conquer_gold_amount(self.config.ruleset, &self.players[conquered as usize]);
        self.players[conquered as usize].gold = 0;
        self.players[conqueror as usize].gold = self.players[conqueror as usize].gold.saturating_add(loot);
        self.players[conqueror as usize].total_gold_earned =
            self.players[conqueror as usize].total_gold_earned.saturating_add(loot);
        self.players[conqueror as usize].players_conquered += 1;

        // Iterative border-expansion sweep (matches AttackExecution.ts handleDeadDefender:
        // tiles bordering conqueror go to conqueror; tiles bordering other enemies go to them!)
        let max_passes = if self.config.ruleset == Ruleset::FrontWars { 10 } else { 64 };
        let mut rem = self.collect_player_tiles(conquered);
        let mut nbuf = [0u32; 4];
        for _ in 0..max_passes {
            if rem.is_empty() {
                break;
            }
            let mut assignments: Vec<(TileRef, PlayerId)> = Vec::new();
            let mut still_rem: Vec<TileRef> = Vec::new();
            for &t in &rem {
                let n = self.map.neighbors4(t, &mut nbuf);
                let mut picked: Option<PlayerId> = None;
                for &nb in &nbuf[..n] {
                    if !self.map.is_land(nb) {
                        continue;
                    }
                    let ow = self.owner(nb);
                    if ow == conqueror {
                        picked = Some(conqueror);
                        break;
                    } else if ow != 0 && ow != conquered && !self.is_allied(conquered, ow) {
                        picked = Some(ow);
                    }
                }
                if let Some(new_ow) = picked {
                    assignments.push((t, new_ow));
                } else {
                    still_rem.push(t);
                }
            }
            if assignments.is_empty() {
                break;
            }
            for (t, new_ow) in assignments {
                self.set_tile_owner(t, new_ow);
            }
            rem = still_rem;
        }
        // Any remaining interior/enclosed tiles adjacent to conqueror sweep cleanly; isolated dead islands -> TN
        for t in rem {
            self.set_tile_owner(t, conqueror);
        }
        // CRITICAL: transfer structures on conquered tiles to their new owners BEFORE handle_player_death!
        self.sync_structures_for_owner(conquered);
        self.handle_player_death(conquered);
    }

    /// 20-tick enclave/encirclement annexation: if any 4-way connected component of `pid`
    /// is completely surrounded by non-friendly enemy territory (no ocean/water shore, no map edge,
    /// no unowned non-fallout escape), annex it for FREE!
    fn annex_surrounded_clusters(&mut self, pid: PlayerId) {
        if self.players[pid as usize].num_tiles_owned == 0 {
            return;
        }
        // Seed from all owned tiles so island components with 0 land-border tiles are accurately classified as largest!
        let owned_seeds = self.collect_player_tiles(pid);
        if owned_seeds.is_empty() {
            return;
        }

        self.scratch_gen = self.scratch_gen.wrapping_add(1);
        if self.scratch_gen == 0 {
            self.scratch_visited.fill(0);
            self.scratch_gen = 1;
        }
        let gen = self.scratch_gen;

        struct CompInfo {
            tiles: Vec<TileRef>,
            touches_escape: bool,
            touches_ally: bool,
            enemy_counts: HashMap<PlayerId, u32>,
        }

        let mut comps: Vec<CompInfo> = Vec::new();
        let mut nbuf = [0u32; 4];

        for &seed in &owned_seeds {
            if self.owner(seed) != pid || self.scratch_visited[seed as usize] == gen {
                continue;
            }
            let mut tiles = Vec::new();
            let mut touches_escape = false;
            let mut touches_ally = false;
            let mut enemy_counts: HashMap<PlayerId, u32> = HashMap::new();

            self.scratch_visited[seed as usize] = gen;
            self.scratch_queue.clear();
            self.scratch_queue.push_back(seed);

            while let Some(u) = self.scratch_queue.pop_front() {
                tiles.push(u);
                if self.map.is_edge(u) || self.map.is_shore(u) {
                    touches_escape = true;
                }
                let n = self.map.neighbors4(u, &mut nbuf);
                for &nb in &nbuf[..n] {
                    if !self.map.is_land(nb) {
                        touches_escape = true;
                        continue;
                    }
                    let nb_owner = self.owner(nb);
                    if nb_owner == pid {
                        if self.scratch_visited[nb as usize] != gen {
                            self.scratch_visited[nb as usize] = gen;
                            self.scratch_queue.push_back(nb);
                        }
                    } else if nb_owner == 0 {
                        // Clean unowned land is an escape; fallout counts as boundary wall in OF
                        if !self.has_fallout(nb) || self.config.ruleset == Ruleset::FrontWars {
                            touches_escape = true;
                        }
                    } else if self.is_allied(pid, nb_owner) {
                        touches_ally = true;
                    } else {
                        *enemy_counts.entry(nb_owner).or_insert(0) += 1;
                    }
                }
            }
            comps.push(CompInfo {
                tiles,
                touches_escape,
                touches_ally,
                enemy_counts,
            });
        }

        if comps.is_empty() {
            return;
        }

        // Largest component is sovereign main body
        let largest_idx = comps
            .iter()
            .enumerate()
            .max_by_key(|(_, c)| c.tiles.len())
            .map(|(i, _)| i)
            .unwrap_or(0);

        let incoming = self.incoming_attacks_map(pid);

        for (idx, comp) in comps.into_iter().enumerate() {
            if comp.touches_escape || comp.enemy_counts.is_empty() {
                continue;
            }
            // Sovereign main body is protected by allies and only annexed if completely surrounded by a SINGLE enemy
            if idx == largest_idx && (comp.touches_ally || comp.enemy_counts.len() > 1) {
                continue;
            }
            // Captor selection (matches upstream largestNeighborAttack priority, fallback to max shared border)
            let attacking_captor = comp
                .enemy_counts
                .keys()
                .filter_map(|&e| incoming.get(&e).map(|&tr| (e, tr)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(e, _)| e);
            let captor = attacking_captor.unwrap_or_else(|| {
                comp.enemy_counts
                    .into_iter()
                    .max_by_key(|&(_, cnt)| cnt)
                    .map(|(e, _)| e)
                    .unwrap()
            });

            let total_owned = self.players[pid as usize].num_tiles_owned as usize;
            if comp.tiles.len() >= total_owned {
                self.conquer_player(captor, pid);
                return;
            } else {
                for t in comp.tiles {
                    self.set_tile_owner(t, captor);
                }
            }
        }
    }

    fn has_enemy_defense_post_nearby(&self, defender: PlayerId, tile: TileRef) -> bool {
        let range = self.map.scaled_radius(30.0);
        let r2 = (range * range) as i64;
        self.structures.iter().any(|s| {
            s.is_ready()
                && s.owner == defender
                && s.unit_type == UnitType::DefensePost
                && self.map.dist_sq(s.tile, tile) <= r2
        })
    }

    fn tick_attacks(&mut self) {
        let num_attacks = self.attacks.len();
        let tick_now = self.tick;
        let instant_thresh = ((rules::INSTANT_CONQUEST_TILES_BASE * self.map.area_scale).ceil() as u32).max(2);
        let mut nbuf = [0u32; 4];

        for i in 0..num_attacks {
            if !self.attacks[i].active {
                continue;
            }
            let attacker = self.attacks[i].attacker;
            let target = self.attacks[i].target;

            if !self.players[attacker as usize].alive {
                self.attacks[i].active = false;
                continue;
            }

            // Retreat execution check (refund without max_t truncation -> overcap decays smoothly!)
            if let Some(exec_tick) = self.attacks[i].retreat_execute_tick {
                if tick_now >= exec_tick {
                    let malus = if target != 0 { rules::RETREAT_MALUS_PERCENT / 100.0 } else { 0.0 };
                    let survivors = self.attacks[i].troops * (1.0 - malus);
                    self.players[attacker as usize].troops += survivors;
                    self.attacks[i].troops = 0.0;
                    self.attacks[i].active = false;
                }
                continue;
            }

            // If newly allied with target, retreat cleanly
            if target != 0 && self.is_allied(attacker, target) {
                let survivors = self.attacks[i].troops;
                self.players[attacker as usize].troops += survivors;
                self.attacks[i].active = false;
                continue;
            }

            if target != 0 && !self.players[target as usize].alive {
                let survivors = self.attacks[i].troops;
                self.players[attacker as usize].troops += survivors;
                self.attacks[i].active = false;
                continue;
            }

            let border_jitter = self.rng.gen_range(0..5) as f64;
            let border_size = (self.attacks[i].border_set.len() as f64) + border_jitter;
            let tile_weight = 1.0 / self.map.area_scale;
            if self.map.area_scale >= 0.99 {
                // Upstream resets tickBudget = 1.0 fresh every tick so slow tiles still advance >= 1 tile/tick
                self.attacks[i].tick_credit = 1.0;
            } else {
                self.attacks[i].tick_credit = (self.attacks[i].tick_credit + 1.0).min(1.0);
            }

            while self.attacks[i].tick_credit > 0.0 {
                if self.attacks[i].troops < 1.0 {
                    self.attacks[i].active = false;
                    break;
                }

                let Some(top) = self.attacks[i].heap.pop() else {
                    // Refund remaining troops when frontier is exhausted (overcap decays smoothly)
                    let survivors = self.attacks[i].troops;
                    self.players[attacker as usize].troops += survivors;
                    self.attacks[i].active = false;
                    break;
                };

                let tile = top.tile;
                self.attacks[i].border_set.remove(&tile);

                if !self.map.is_land(tile) || self.owner(tile) != target {
                    continue;
                }

                // Verify still adjacent to attacker
                let n = self.map.neighbors4(tile, &mut nbuf);
                let mut on_border = false;
                for &nb in &nbuf[..n] {
                    if self.owner(nb) == attacker {
                        on_border = true;
                        break;
                    }
                }
                if !on_border {
                    continue;
                }

                let defender_info = if target != 0 {
                    let dp = &self.players[target as usize];
                    Some(rules::DefenderInfo {
                        player_type: dp.player_type,
                        num_tiles: dp.num_tiles_owned,
                        troops: dp.troops,
                        is_traitor: dp.is_traitor(tick_now),
                    })
                } else {
                    None
                };

                let def_post = target != 0 && self.has_enemy_defense_post_nearby(target, tile);
                let fallout_ratio = if self.has_fallout(tile) {
                    Some((self.num_fallout_tiles as f64) / (self.map.num_land_tiles.max(1) as f64))
                } else {
                    None
                };

                let outcome = rules::compute_attack_logic(&rules::AttackCalcInput {
                    ruleset: self.config.ruleset,
                    terrain: self.map.terrain_type(tile),
                    attack_troops: self.attacks[i].troops,
                    attacker_type: self.players[attacker as usize].player_type,
                    attacker_tiles: self.players[attacker as usize].num_tiles_owned,
                    attacker_efficiency_mult: self.players[attacker as usize].buffs.attack_efficiency_mult,
                    defender: defender_info,
                    defender_has_defense_post: def_post,
                    fallout_ratio,
                    border_size: border_size.max(1.0),
                    linear_scale: self.map.linear_scale,
                    area_scale: self.map.area_scale,
                });

                // Unbiased coarse-tile last-troop conservation (prevents tiny-attack free-tile exploit on coarse maps)
                if self.map.area_scale < 0.99 && self.attacks[i].troops < outcome.attacker_troop_loss {
                    let win_prob = (self.attacks[i].troops / outcome.attacker_troop_loss.max(1.0)).clamp(0.0, 1.0);
                    self.attacks[i].troops = 0.0;
                    self.attacks[i].active = false;
                    if !self.rng.gen_bool(win_prob) {
                        break;
                    }
                    if target != 0 {
                        let dp = &mut self.players[target as usize];
                        dp.troops = (dp.troops - outcome.defender_troop_loss * win_prob).max(0.0);
                    }
                    self.set_tile_owner(tile, attacker);
                    break;
                }

                // Cap single full-map tile tick cost to <= 1.0 (scaled by tile_weight on coarse maps)
                // so defended Mountain/Fallout fights never stall 10x-50x behind upstream!
                let capped_tick_frac = outcome.tick_fraction.min(tile_weight);
                self.attacks[i].tick_credit -= capped_tick_frac;
                self.attacks[i].troops = (self.attacks[i].troops - outcome.attacker_troop_loss).max(0.0);
                if target != 0 {
                    let dp = &mut self.players[target as usize];
                    dp.troops = (dp.troops - outcome.defender_troop_loss).max(0.0);
                }

                // Enqueue neighbors BEFORE set_tile_owner (matches upstream AttackExecution addNeighbors order!)
                let mut tmp_heap = std::mem::take(&mut self.attacks[i].heap);
                let mut tmp_set = std::mem::take(&mut self.attacks[i].border_set);
                self.enqueue_attack_neighbors(tile, attacker, target, &mut tmp_heap, &mut tmp_set);
                self.attacks[i].heap = tmp_heap;
                self.attacks[i].border_set = tmp_set;

                self.set_tile_owner(tile, attacker);

                // Instant conquest check (< 100 virtual tiles)
                if target != 0 && self.players[target as usize].num_tiles_owned < instant_thresh {
                    self.conquer_player(attacker, target);
                    let survivors = self.attacks[i].troops;
                    self.players[attacker as usize].troops += survivors;
                    self.attacks[i].active = false;
                    break;
                }
            }
        }

        self.attacks.retain(|a| a.active);
    }

    fn tick_structures(&mut self) {
        let tick_now = self.tick;
        let ruleset = self.config.ruleset;
        let global_gold_mult = self.config.gold_multiplier;

        // 1. Progress construction & clean expired cooldowns
        let silo_cd = rules::silo_cooldown(ruleset);
        let sam_cd = rules::sam_cooldown(ruleset);
        for s in &mut self.structures {
            if !s.alive {
                continue;
            }
            if s.construction_ticks_left > 0 {
                s.construction_ticks_left -= 1;
            }
            match s.unit_type {
                UnitType::MissileSilo => {
                    s.cooldown_queue.retain(|&lt| tick_now < lt + silo_cd);
                }
                UnitType::SAMLauncher => {
                    s.cooldown_queue.retain(|&lt| tick_now < lt + sam_cd);
                }
                _ => {}
            }
        }

        // 2. Ports spawn Trade Ships (checked every 10 ticks)
        let active_trade_count = self.trade_ships.iter().filter(|ts| ts.alive).count() as u32;
        let ready_ports: Vec<(usize, u32, PlayerId, TileRef, u16, u16)> = self
            .structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_ready() && s.unit_type == UnitType::Port)
            .map(|(i, s)| (i, s.id, s.owner, s.tile, s.level, s.trade_rejections))
            .collect();

        let mut new_trade_ships = Vec::new();
        for &(idx, port_id, owner, tile, level, rejections) in &ready_ports {
            if (tick_now + port_id) % 10 != 0 {
                continue;
            }
            let src_wcomp = self.map.adjacent_water_comp(tile);
            let player_port_levels = self.players[owner as usize].owned_count(UnitType::Port);

            // Eligible destination ports (other players who canTrade, same water component in OF)
            let eligible: Vec<(u32, PlayerId, TileRef, u16)> = ready_ports
                .iter()
                .filter(|&&(_, _did, downer, dtile, _, _)| {
                    downer != owner
                        && self.can_trade(owner, downer)
                        && (ruleset == Ruleset::FrontWars
                            || self.map.adjacent_water_comp(dtile) == src_wcomp)
                })
                .map(|&(_, did, downer, dtile, dlvl, _)| (did, downer, dtile, dlvl))
                .collect();
            if eligible.is_empty() {
                continue;
            }

            let mut cur_rej = rejections;
            for _ in 0..level {
                let rate = rules::trade_ship_spawn_rate(
                    ruleset,
                    active_trade_count + new_trade_ships.len() as u32,
                    cur_rej,
                    player_port_levels,
                );
                if self.rng.gen_range(0..rate.max(1)) == 0 {
                    cur_rej = 0;
                    // Upstream weighted destination pick: level * (1 + closeBonus + allyBonus)
                    let mut dists: Vec<(usize, u32)> = eligible
                        .iter()
                        .enumerate()
                        .map(|(ei, &(_, _, dtile, _))| (ei, self.map.manhattan_dist(tile, dtile)))
                        .collect();
                    dists.sort_by_key(|&(_, d)| d);
                    let close_n = (eligible.len() / 3).clamp(4.min(eligible.len()), eligible.len());
                    let close_set: HashSet<usize> = dists.iter().take(close_n).map(|&(ei, _)| ei).collect();
                    let min_close_dist = (300.0 * self.map.linear_scale) as u32;

                    let mut weights: Vec<f64> = Vec::with_capacity(eligible.len());
                    let mut total_w = 0.0f64;
                    for (ei, &(_, downer, dtile, dlvl)) in eligible.iter().enumerate() {
                        let md = self.map.manhattan_dist(tile, dtile);
                        let close_bonus = if close_set.contains(&ei)
                            && (ruleset == Ruleset::FrontWars || md >= min_close_dist)
                        {
                            0.5
                        } else {
                            0.0
                        };
                        let ally_bonus = if self.is_allied(owner, downer) { 1.0 } else { 0.0 };
                        let w = (dlvl.max(1) as f64) * (1.0 + close_bonus + ally_bonus);
                        weights.push(w);
                        total_w += w;
                    }
                    let mut roll = self.rng.gen::<f64>() * total_w;
                    let mut pick = 0usize;
                    for (ei, &w) in weights.iter().enumerate() {
                        roll -= w;
                        if roll <= 0.0 {
                            pick = ei;
                            break;
                        }
                    }
                    let (dst_id, _dst_owner, dst_tile, _dlvl) = eligible[pick];
                    let raw_dist = (self.map.dist_sq(tile, dst_tile) as f64).sqrt();
                    let virtual_dist = (self.map.to_virtual_dist(raw_dist) * 1.15).ceil().max(20.0) as u32;
                    let id = self.next_unit_id;
                    self.next_unit_id += 1;
                    new_trade_ships.push(TradeShip {
                        id,
                        orig_owner: owner,
                        owner,
                        src_port_id: port_id,
                        dst_port_id: dst_id,
                        src_tile: tile,
                        dst_tile,
                        current_tile: tile,
                        dist_total: virtual_dist,
                        ticks_traveled: 0,
                        safe_until_tick: tick_now + 20,
                        was_captured: false,
                        alive: true,
                    });
                    // Upstream PortExecution returns immediately after spawning max 1 trade ship per check!
                    break;
                } else {
                    cur_rej = cur_rej.saturating_add(1);
                }
            }
            self.structures[idx].trade_rejections = cur_rej;
        }
        self.trade_ships.extend(new_trade_ships);

        // 3. Factories & multi-hop connected Rail network -> Train gold income!
        let max_rail_range = self.map.scaled_radius(match ruleset {
            Ruleset::FrontWars => 80.0,
            Ruleset::OpenFront => 110.0,
        });
        let max_rail_r2 = (max_rail_range * max_rail_range) as i64;
        let min_rail_r2 = (self.map.scaled_radius(15.0).powi(2)) as i64;

        let stations: Vec<(PlayerId, UnitType, TileRef, u16)> = self
            .structures
            .iter()
            .filter(|s| {
                s.is_ready()
                    && matches!(s.unit_type, UnitType::City | UnitType::Port | UnitType::Factory)
            })
            .map(|s| (s.owner, s.unit_type, s.tile, s.level))
            .collect();

        let factory_indices: Vec<usize> = self
            .structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_ready() && s.unit_type == UnitType::Factory)
            .map(|(i, _)| i)
            .collect();

        // Estimate active train units globally for OpenFront trainSaturation (approx 7 units per active train)
        let est_train_units = (factory_indices.len() as u32) * 14;
        let of_train_sat = rules::openfront_train_saturation(est_train_units);

        for idx in factory_indices {
            let s = &self.structures[idx];
            if tick_now < s.last_train_tick + 10 {
                continue;
            }
            let owner = s.owner;
            let ftile = s.tile;
            let flvl = s.level;

            // Multi-hop connected rail cluster BFS across tradable stations within max_rail_r2!
            let mut visited_st = vec![false; stations.len()];
            let mut bfs = VecDeque::new();
            let mut cluster_stops: Vec<(PlayerId, UnitType, u16)> = Vec::new();
            for (si, &(so, sut, stile, slvl)) in stations.iter().enumerate() {
                if so != owner && !self.can_trade(owner, so) {
                    continue;
                }
                let d2 = self.map.dist_sq(ftile, stile);
                if d2 >= min_rail_r2 && d2 <= max_rail_r2 {
                    visited_st[si] = true;
                    bfs.push_back(stile);
                    if ruleset == Ruleset::FrontWars || sut != UnitType::Factory {
                        cluster_stops.push((so, sut, slvl));
                    }
                }
            }
            while let Some(cur_t) = bfs.pop_front() {
                if cluster_stops.len() >= 16 {
                    break;
                }
                for (si, &(so, sut, stile, slvl)) in stations.iter().enumerate() {
                    if visited_st[si] || (so != owner && !self.can_trade(owner, so)) {
                        continue;
                    }
                    let d2 = self.map.dist_sq(cur_t, stile);
                    if d2 >= min_rail_r2 && d2 <= max_rail_r2 {
                        visited_st[si] = true;
                        bfs.push_back(stile);
                        if ruleset == Ruleset::FrontWars || sut != UnitType::Factory {
                            cluster_stops.push((so, sut, slvl));
                        }
                    }
                }
            }

            if cluster_stops.is_empty() {
                continue;
            }

            let num_factories = self.players[owner as usize].owned_count(UnitType::Factory);
            let spawn_rate = match ruleset {
                Ruleset::FrontWars => (40.0 * (cluster_stops.len() as f64).sqrt()).round().min(1400.0).max(10.0) as u32,
                Ruleset::OpenFront => {
                    let rate_base = ((num_factories as f64 + 20.0) * 165.0) / 21.0;
                    let boost = rules::small_economy_spawn_boost(num_factories);
                    (rate_base / (boost * of_train_sat)).floor().max(10.0) as u32
                }
            };

            let mut spawned = false;
            for _ in 0..flvl {
                if self.rng.gen_range(0..spawn_rate) == 0 {
                    spawned = true;
                    let max_visits = if ruleset == Ruleset::OpenFront {
                        cluster_stops.len().min(12)
                    } else {
                        cluster_stops.len().min(4)
                    };
                    let visits = self.rng.gen_range(1..=max_visits);
                    for v in 0..visits {
                        let pick = self.rng.gen_range(0..cluster_stops.len());
                        let (st_owner, st_ut, st_lvl) = cluster_stops[pick];
                        let is_self = st_owner == owner;
                        let is_ally = !is_self && self.is_allied(owner, st_owner);
                        let g = rules::train_gold(
                            ruleset,
                            st_ut,
                            is_self,
                            is_ally,
                            st_lvl,
                            v as u32,
                            global_gold_mult * self.players[owner as usize].buffs.gold_mult,
                        );
                        self.players[owner as usize].gold = self.players[owner as usize].gold.saturating_add(g);
                        self.players[owner as usize].total_gold_earned =
                            self.players[owner as usize].total_gold_earned.saturating_add(g);
                        if !is_self && (ruleset == Ruleset::OpenFront || is_ally) {
                            let g_other = rules::train_gold(
                                ruleset,
                                st_ut,
                                false,
                                is_ally,
                                st_lvl,
                                v as u32,
                                global_gold_mult * self.players[st_owner as usize].buffs.gold_mult,
                            );
                            self.players[st_owner as usize].gold =
                                self.players[st_owner as usize].gold.saturating_add(g_other);
                            self.players[st_owner as usize].total_gold_earned =
                                self.players[st_owner as usize].total_gold_earned.saturating_add(g_other);
                        }
                    }
                    // Upstream TrainStationExecution spawns max 1 train per 10-tick cooldown!
                    break;
                }
            }
            if spawned {
                self.structures[idx].last_train_tick = tick_now;
            }
        }

        // 4. SAM Launchers intercept incoming hostile nukes!
        self.tick_sams();
    }

    fn tick_sams(&mut self) {
        if self.nukes.is_empty() {
            return;
        }
        let tick_now = self.tick;
        let ruleset = self.config.ruleset;
        let sam_cd = rules::sam_cooldown(ruleset);

        for s_idx in 0..self.structures.len() {
            let s = &self.structures[s_idx];
            if !s.is_ready() || s.unit_type != UnitType::SAMLauncher {
                continue;
            }
            let active_cd = s.cooldown_queue.iter().filter(|&&lt| tick_now < lt + sam_cd).count();
            let avail_shots = (s.level as usize).saturating_sub(active_cd);
            if avail_shots == 0 {
                continue;
            }

            let sam_owner = s.owner;
            let sam_tile = s.tile;
            // Exact OpenFront dynamic SAM range ramp over 45 ticks (fixed 70 in FrontWars)
            let sam_range_full = rules::dynamic_sam_range_full(ruleset, s, tick_now);
            let sam_range = self.map.scaled_radius(sam_range_full);
            let sam_r2 = (sam_range * sam_range) as i64;
            let targetable_r2 = (self.map.scaled_radius(150.0).powi(2)) as i64;

            if ruleset == Ruleset::FrontWars {
                // FrontWars SAM priority: MIRVWarhead FIRST (search<=400, manhattan(sam, dst)<50),
                // then HydrogenBomb, then AtomBomb within r=70!
                let mirv_search_r2 = (self.map.scaled_radius(400.0).powi(2)) as i64;
                let mirv_bulk_r = (50.0 * self.map.linear_scale).max(4.0) as u32;

                let mut best_nuke: Option<(i32, usize)> = None;
                for (n_idx, nk) in self.nukes.iter().enumerate() {
                    if !nk.alive || nk.targeted_by_sam {
                        continue;
                    }
                    if nk.owner == sam_owner || self.is_allied(sam_owner, nk.owner) {
                        continue;
                    }
                    if nk.unit_type == UnitType::MIRV {
                        continue;
                    }
                    if nk.unit_type == UnitType::MIRVWarhead {
                        if self.map.dist_sq(sam_tile, nk.current_tile) <= mirv_search_r2
                            && self.map.manhattan_dist(sam_tile, nk.dst_tile) < mirv_bulk_r
                        {
                            let prio = 10; // Highest priority in FrontWars!
                            if best_nuke.map_or(true, |(bp, _)| prio > bp) {
                                best_nuke = Some((prio, n_idx));
                            }
                        }
                    } else if nk.wait_ticks == 0 {
                        let in_target_win = self.map.dist_sq(nk.current_tile, nk.dst_tile) <= targetable_r2
                            || self.map.dist_sq(nk.current_tile, nk.src_tile) <= targetable_r2;
                        let in_range = self.map.dist_sq(sam_tile, nk.dst_tile) <= sam_r2
                            || self.map.dist_sq(sam_tile, nk.current_tile) <= sam_r2;
                        if in_target_win && in_range {
                            let prio = if nk.unit_type == UnitType::HydrogenBomb { 3 } else { 2 };
                            if best_nuke.map_or(true, |(bp, _)| prio > bp) {
                                best_nuke = Some((prio, n_idx));
                            }
                        }
                    }
                }

                if let Some((_, n_idx)) = best_nuke {
                    self.structures[s_idx].cooldown_queue.push(tick_now);
                    let nk_type = self.nukes[n_idx].unit_type;
                    let hit_chance = rules::sam_hit_chance(ruleset, nk_type);
                    let hit = hit_chance >= 1.0 || self.rng.gen::<f64>() < hit_chance;
                    // CRITICAL fix: only mark targeted_by_sam on HIT so other SAMs can still intercept on miss!
                    if hit {
                        self.nukes[n_idx].targeted_by_sam = true;
                        if nk_type == UnitType::MIRVWarhead {
                            for nk in &mut self.nukes {
                                if nk.alive
                                    && nk.unit_type == UnitType::MIRVWarhead
                                    && nk.owner != sam_owner
                                    && self.map.manhattan_dist(sam_tile, nk.dst_tile) < mirv_bulk_r
                                {
                                    nk.alive = false;
                                }
                            }
                        } else {
                            self.nukes[n_idx].alive = false;
                        }
                    }
                }
            } else {
                // OpenFront SAM: fires up to `avail_shots` distinct targets in the same tick,
                // includes wait_ticks > 0 warheads, uses exact upstream score formula!
                let mut candidates: Vec<(f64, usize)> = Vec::new();
                for (n_idx, nk) in self.nukes.iter().enumerate() {
                    if !nk.alive || nk.targeted_by_sam || nk.unit_type == UnitType::MIRV {
                        continue;
                    }
                    if nk.owner == sam_owner || self.is_allied(sam_owner, nk.owner) {
                        continue;
                    }
                    let in_target_win = nk.unit_type == UnitType::MIRVWarhead
                        || self.map.dist_sq(nk.current_tile, nk.dst_tile) <= targetable_r2
                        || self.map.dist_sq(nk.current_tile, nk.src_tile) <= targetable_r2;
                    let d2_cur = self.map.dist_sq(sam_tile, nk.current_tile);
                    let d2_dst = self.map.dist_sq(sam_tile, nk.dst_tile);
                    if in_target_win && (d2_cur <= sam_r2 || d2_dst <= sam_r2) {
                        let type_bonus = if nk.unit_type == UnitType::HydrogenBomb {
                            70_001.0
                        } else {
                            0.0
                        };
                        let dist_v = self.map.to_virtual_dist((d2_cur.min(d2_dst) as f64).sqrt());
                        let eta = nk.total_ticks.saturating_sub(nk.elapsed_ticks) as f64 + nk.wait_ticks as f64;
                        let score = type_bonus
                            + (200_000.0 - 1000.0 * dist_v).max(0.0)
                            + (10_000.0 - 100.0 * eta).max(0.0);
                        candidates.push((score, n_idx));
                    }
                }
                candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
                for &(_, n_idx) in candidates.iter().take(avail_shots) {
                    self.structures[s_idx].cooldown_queue.push(tick_now);
                    self.nukes[n_idx].targeted_by_sam = true;
                    self.nukes[n_idx].alive = false;
                }
            }
        }
    }

    fn tick_boats(&mut self) {
        let mut arrivals = Vec::new();
        for (idx, b) in self.boats.iter_mut().enumerate() {
            if !b.alive {
                continue;
            }
            if b.ticks_remaining > 0 {
                b.ticks_remaining -= 1;
                let prog = 1.0 - (b.ticks_remaining as f64) / (b.total_ticks.max(1) as f64);
                let (sx, sy) = self.map.coords(b.src_tile);
                let (dx, dy) = self.map.coords(b.dst_tile);
                let cx = ((sx as f64) + ((dx as f64) - (sx as f64)) * prog)
                    .round()
                    .clamp(0.0, (self.map.width - 1) as f64) as u32;
                let cy = ((sy as f64) + ((dy as f64) - (sy as f64)) * prog)
                    .round()
                    .clamp(0.0, (self.map.height - 1) as f64) as u32;
                b.current_tile = self.map.tile_ref(cx, cy);
            }
            if b.ticks_remaining == 0 {
                b.alive = false;
                arrivals.push((idx, b.owner, b.dst_tile, b.troops));
            }
        }

        for (_, owner, dst, troops) in arrivals {
            if !self.players[owner as usize].alive {
                continue;
            }
            let cur_owner = self.owner(dst);
            if cur_owner == owner {
                let malus = if self.config.ruleset == Ruleset::OpenFront { 0.25 } else { 0.0 };
                let refund = (troops as f64) * (1.0 - malus);
                self.players[owner as usize].troops += refund;
            } else if cur_owner != 0 && self.is_allied(owner, cur_owner) {
                self.players[owner as usize].troops += troops as f64;
            } else if cur_owner != 0 && !self.can_attack_player(owner, cur_owner) {
                // Refund troops cleanly instead of silently losing them!
                self.players[owner as usize].troops += troops as f64;
            } else {
                // Establish beachhead tile and start amphibious attack; refund if launch fails!
                self.set_tile_owner(dst, owner);
                if !self.start_land_attack(owner, cur_owner, troops, Some(dst), false) {
                    self.players[owner as usize].troops += troops as f64;
                }
            }
        }
        self.boats.retain(|b| b.alive);
    }

    fn tick_trade_ships(&mut self) {
        // Cancel mid-voyage trade ships whose destination port died or became embargoed
        let mut live_ports: HashMap<u32, PlayerId> = HashMap::new();
        for s in &self.structures {
            if s.alive && s.unit_type == UnitType::Port {
                live_ports.insert(s.id, s.owner);
            }
        }

        let mut completed = Vec::new();
        for ts in &mut self.trade_ships {
            if !ts.alive {
                continue;
            }
            let dst_ow = live_ports.get(&ts.dst_port_id).copied();
            if let Some(do_) = dst_ow {
                if !ts.was_captured {
                    if let Some(&so) = live_ports.get(&ts.src_port_id) {
                        if so == do_
                            || self.players[so as usize].embargoes.contains_key(&do_)
                            || self.players[do_ as usize].embargoes.contains_key(&so)
                        {
                            ts.alive = false;
                            continue;
                        }
                    }
                }
            } else {
                ts.alive = false;
                continue;
            }

            ts.ticks_traveled += 1;
            let prog = (ts.ticks_traveled as f64) / (ts.dist_total.max(1) as f64);
            let (sx, sy) = self.map.coords(ts.src_tile);
            let (dx, dy) = self.map.coords(ts.dst_tile);
            let cx = ((sx as f64) + ((dx as f64) - (sx as f64)) * prog.min(1.0))
                .round()
                .clamp(0.0, (self.map.width - 1) as f64) as u32;
            let cy = ((sy as f64) + ((dy as f64) - (sy as f64)) * prog.min(1.0))
                .round()
                .clamp(0.0, (self.map.height - 1) as f64) as u32;
            ts.current_tile = self.map.tile_ref(cx, cy);

            if ts.ticks_traveled >= ts.dist_total {
                ts.alive = false;
                completed.push((ts.owner, ts.src_port_id, ts.dst_port_id, ts.dist_total, ts.was_captured));
            }
        }

        let ruleset = self.config.ruleset;
        let gmult = self.config.gold_multiplier;
        for (owner, src_pid, dst_pid, dist, was_captured) in completed {
            let dst_owner = live_ports.get(&dst_pid).copied();
            let src_owner = live_ports.get(&src_pid).copied();

            if was_captured {
                if self.players[owner as usize].alive {
                    let pl = self.players[owner as usize].owned_count(UnitType::Port);
                    let gold = rules::trade_ship_gold(
                        ruleset,
                        dist as f64,
                        pl,
                        gmult * self.players[owner as usize].buffs.gold_mult,
                    );
                    self.players[owner as usize].gold = self.players[owner as usize].gold.saturating_add(gold);
                    self.players[owner as usize].total_gold_earned =
                        self.players[owner as usize].total_gold_earned.saturating_add(gold);
                }
            } else if let (Some(so), Some(do_)) = (src_owner, dst_owner) {
                if so != do_ && self.can_trade(so, do_) {
                    for p_id in [so, do_] {
                        if self.players[p_id as usize].alive {
                            let pl = self.players[p_id as usize].owned_count(UnitType::Port);
                            let gold = rules::trade_ship_gold(
                                ruleset,
                                dist as f64,
                                pl,
                                gmult * self.players[p_id as usize].buffs.gold_mult,
                            );
                            self.players[p_id as usize].gold =
                                self.players[p_id as usize].gold.saturating_add(gold);
                            self.players[p_id as usize].total_gold_earned =
                                self.players[p_id as usize].total_gold_earned.saturating_add(gold);
                        }
                    }
                }
            }
        }
        self.trade_ships.retain(|ts| ts.alive);
    }

    fn tick_warships(&mut self) {
        let tick_now = self.tick;
        let ruleset = self.config.ruleset;
        let target_r2 = (self.map.scaled_radius(130.0).powi(2)) as i64;
        let patrol_r2 = (self.map.scaled_radius(100.0).powi(2)) as i64;
        let heal_r2 = (self.map.scaled_radius(150.0).powi(2)) as i64;
        let dock_r2 = (self.map.scaled_radius(10.0).powi(2).max(4.0)) as i64;
        // Scale-invariant movement cadence (1 virtual tile/tick)
        let move_every = (1.0 / self.map.linear_scale).round().max(1.0) as u32;

        // Map live ports for fast trade-ship destination ownership & OpenFront repair docking
        let port_info: HashMap<u32, (PlayerId, TileRef, u16)> = self
            .structures
            .iter()
            .filter(|s| s.is_ready() && s.unit_type == UnitType::Port)
            .map(|s| (s.id, (s.owner, s.tile, s.level)))
            .collect();

        let num_w = self.warships.len();
        for i in 0..num_w {
            if !self.warships[i].alive {
                continue;
            }
            let owner = self.warships[i].owner;
            let wtile = self.warships[i].tile;
            let vet = self.warships[i].veterancy;

            // OpenFront auto-retreat to nearest Port when HP < 75% (unless manually overridden)
            if ruleset == Ruleset::OpenFront {
                let hp_thresh = (self.warships[i].max_health * 75) / 100;
                if self.warships[i].health < hp_thresh && tick_now >= self.warships[i].manual_override_until {
                    if self.warships[i].retreating_to_port.is_none() {
                        let wcomp = self.map.water_comp[wtile as usize];
                        let nearest = port_info
                            .iter()
                            .filter(|(_, &(po, pt, _))| {
                                po == owner && (wcomp == 0 || self.map.adjacent_water_comp(pt) == wcomp)
                            })
                            .min_by_key(|(_, &(_, pt, _))| self.map.dist_sq(wtile, pt))
                            .map(|(&pid, _)| pid);
                        self.warships[i].retreating_to_port = nearest;
                    }
                } else if self.warships[i].health >= self.warships[i].max_health {
                    self.warships[i].retreating_to_port = None;
                }
            }

            let move_target = if let Some(pid) = self.warships[i].retreating_to_port {
                port_info.get(&pid).map(|&(_, pt, _)| pt).unwrap_or(self.warships[i].patrol_tile)
            } else {
                self.warships[i].patrol_tile
            };

            // Water-only movement paced by linear_scale (never walks across continents!)
            if wtile != move_target && (tick_now + self.warships[i].id) % move_every == 0 {
                let cur_wcomp = self.map.water_comp[wtile as usize];
                let mut nbuf = [0u32; 4];
                let nn = self.map.neighbors4(wtile, &mut nbuf);
                let cur_d2 = self.map.dist_sq(wtile, move_target);
                let mut best_step: Option<(i64, TileRef)> = None;
                for &nb in &nbuf[..nn] {
                    if self.map.is_water(nb)
                        && (cur_wcomp == 0 || self.map.water_comp[nb as usize] == cur_wcomp)
                    {
                        let d2 = self.map.dist_sq(nb, move_target);
                        if d2 < cur_d2 && best_step.map_or(true, |(bd, _)| d2 < bd) {
                            best_step = Some((d2, nb));
                        }
                    }
                }
                if let Some((_, nt)) = best_step {
                    self.warships[i].tile = nt;
                }
            }

            // Passive healing + OpenFront docked repair healing (+5 * port.level HP/tick)
            let is_docked = if let Some(pid) = self.warships[i].retreating_to_port {
                if let Some(&(_, pt, plvl)) = port_info.get(&pid) {
                    if self.map.dist_sq(self.warships[i].tile, pt) <= dock_r2 {
                        let heal = 5 * (plvl as i32);
                        self.warships[i].health = (self.warships[i].health + heal).min(self.warships[i].max_health);
                        true
                    } else {
                        false
                    }
                } else {
                    self.warships[i].retreating_to_port = None;
                    false
                }
            } else {
                false
            };

            if !is_docked && self.warships[i].health < self.warships[i].max_health {
                let can_heal = match ruleset {
                    Ruleset::FrontWars => self.players[owner as usize].owned_count(UnitType::Port) > 0,
                    Ruleset::OpenFront => port_info
                        .values()
                        .any(|&(po, pt, _)| po == owner && self.map.dist_sq(pt, self.warships[i].tile) <= heal_r2),
                };
                if can_heal {
                    self.warships[i].health = (self.warships[i].health + 1).min(self.warships[i].max_health);
                }
            }

            if is_docked {
                continue;
            }

            let cur_w_tile = self.warships[i].tile;
            let ptile = self.warships[i].patrol_tile;
            let ready_to_fire = tick_now > self.warships[i].last_fire_tick + 20;

            // 1. Priority: shoot enemy TransportShip in range (gated by ready_to_fire, does NOT reset last_fire_tick!)
            if ready_to_fire {
                let mut killed_boat = false;
                for b_idx in 0..self.boats.len() {
                    let b_alive = self.boats[b_idx].alive;
                    let b_owner = self.boats[b_idx].owner;
                    let b_tile = self.boats[b_idx].current_tile;
                    if b_alive
                        && b_owner != owner
                        && !self.is_allied(owner, b_owner)
                        && (ruleset == Ruleset::FrontWars || self.can_attack_player(owner, b_owner))
                        && self.map.dist_sq(cur_w_tile, b_tile) <= target_r2
                    {
                        self.boats[b_idx].alive = false;
                        killed_boat = true;
                        break;
                    }
                }
                if killed_boat {
                    if ruleset == Ruleset::OpenFront && self.warships[i].veterancy < 3 {
                        self.warships[i].vet_points += 25;
                        if self.warships[i].vet_points >= 250 {
                            self.warships[i].vet_points -= 250;
                            self.warships[i].veterancy += 1;
                            self.warships[i].max_health = 1000 + (self.warships[i].veterancy as i32) * 200;
                        }
                    }
                    continue;
                }

                // 2. Priority: shoot enemy Warship in range (21-tick cooldown: `tick_now > last_fire_tick + 20`)
                let mut target_w: Option<usize> = None;
                let mut best_d2 = i64::MAX;
                for j in 0..num_w {
                    if i == j || !self.warships[j].alive {
                        continue;
                    }
                    let o2 = self.warships[j].owner;
                    if o2 == owner || self.is_allied(owner, o2) {
                        continue;
                    }
                    if ruleset == Ruleset::OpenFront && !self.can_attack_player(owner, o2) {
                        continue;
                    }
                    // Docked ships in OpenFront are untargetable
                    if let Some(pid2) = self.warships[j].retreating_to_port {
                        if let Some(&(_, pt2, _)) = port_info.get(&pid2) {
                            if self.map.dist_sq(self.warships[j].tile, pt2) <= dock_r2 {
                                continue;
                            }
                        }
                    }
                    let d2 = self.map.dist_sq(cur_w_tile, self.warships[j].tile);
                    if d2 <= target_r2 && d2 < best_d2 {
                        best_d2 = d2;
                        target_w = Some(j);
                    }
                }
                if let Some(j) = target_w {
                    self.warships[i].last_fire_tick = tick_now;
                    let roll = self.rng.gen_range(1..=5);
                    let mut dmg = (roll - 1) * 25 + 200;
                    if ruleset == Ruleset::OpenFront {
                        dmg = (dmg * (100 + (vet as i32) * 20)) / 100;
                    }
                    self.warships[j].health -= dmg;
                    if self.warships[j].health <= 0 {
                        self.warships[j].alive = false;
                        let dead_owner = self.warships[j].owner;
                        if let Some(c) = self.players[dead_owner as usize].units_owned.get_mut(&UnitType::Warship) {
                            *c = c.saturating_sub(1);
                        }
                        if ruleset == Ruleset::OpenFront && self.warships[i].veterancy < 3 {
                            self.warships[i].veterancy += 1;
                            self.warships[i].vet_points = 0;
                            self.warships[i].max_health = 1000 + (self.warships[i].veterancy as i32) * 200;
                        }
                    }
                    continue;
                }
            }

            // 3. Priority: pirate unprotected hostile TradeShip (NEVER own/ally-bound ships; reroute to captor's Port!)
            if self.players[owner as usize].owned_count(UnitType::Port) > 0 {
                let mut captured_trade = false;
                let wcomp = self.map.water_comp[cur_w_tile as usize];
                let captor_port = port_info
                    .iter()
                    .filter(|(_, &(po, pt, _))| {
                        po == owner && (wcomp == 0 || self.map.adjacent_water_comp(pt) == wcomp)
                    })
                    .min_by_key(|(_, &(_, pt, _))| self.map.dist_sq(cur_w_tile, pt))
                    .map(|(&pid, &(_, pt, _))| (pid, pt));

                if let Some((cap_pid, cap_pt)) = captor_port {
                    for ts_idx in 0..self.trade_ships.len() {
                        let ts = &self.trade_ships[ts_idx];
                        if !ts.alive || tick_now <= ts.safe_until_tick || ts.owner == owner {
                            continue;
                        }
                        if self.is_allied(owner, ts.owner) {
                            continue;
                        }
                        // Never pirate trade ships destined for our OWN or an ALLY's port!
                        if let Some(&(dst_po, _, _)) = port_info.get(&ts.dst_port_id) {
                            if dst_po == owner || self.is_allied(owner, dst_po) {
                                continue;
                            }
                        }
                        if self.map.dist_sq(cur_w_tile, ts.current_tile) <= target_r2
                            && self.map.dist_sq(ptile, ts.current_tile) <= patrol_r2
                        {
                            let ts_mut = &mut self.trade_ships[ts_idx];
                            ts_mut.owner = owner;
                            ts_mut.was_captured = true;
                            ts_mut.dst_port_id = cap_pid;
                            ts_mut.src_tile = ts_mut.current_tile;
                            ts_mut.dst_tile = cap_pt;
                            let raw_d = (self.map.dist_sq(ts_mut.current_tile, cap_pt) as f64).sqrt();
                            ts_mut.dist_total = (self.map.to_virtual_dist(raw_d) * 1.15).ceil().max(10.0) as u32;
                            ts_mut.ticks_traveled = 0;
                            ts_mut.safe_until_tick = tick_now + 20;
                            captured_trade = true;
                            break;
                        }
                    }
                }
                if captured_trade && ruleset == Ruleset::OpenFront && self.warships[i].veterancy < 3 {
                    self.warships[i].vet_points += 10;
                    if self.warships[i].vet_points >= 250 {
                        self.warships[i].vet_points -= 250;
                        self.warships[i].veterancy += 1;
                        self.warships[i].max_health = 1000 + (self.warships[i].veterancy as i32) * 200;
                    }
                }
            }
        }

        self.warships.retain(|w| w.alive);
    }

    fn tick_nukes(&mut self) {
        let mut detonations = Vec::new();
        let mut mirv_separations = Vec::new();

        for nk in &mut self.nukes {
            if !nk.alive {
                continue;
            }
            if nk.wait_ticks > 0 {
                nk.wait_ticks -= 1;
                continue;
            }
            nk.elapsed_ticks += 1;
            let prog = (nk.elapsed_ticks as f64) / (nk.total_ticks.max(1) as f64);
            let (sx, sy) = self.map.coords(nk.src_tile);
            let (dx, dy) = self.map.coords(nk.dst_tile);
            let cx = ((sx as f64) + ((dx as f64) - (sx as f64)) * prog.min(1.0))
                .round()
                .clamp(0.0, (self.map.width - 1) as f64) as u32;
            let cy = ((sy as f64) + ((dy as f64) - (sy as f64)) * prog.min(1.0))
                .round()
                .clamp(0.0, (self.map.height - 1) as f64) as u32;
            nk.current_tile = self.map.tile_ref(cx, cy);

            if nk.elapsed_ticks >= nk.total_ticks {
                nk.alive = false;
                if nk.unit_type == UnitType::MIRV {
                    mirv_separations.push((nk.owner, nk.dst_tile, nk.target_player));
                } else {
                    detonations.push((nk.owner, nk.unit_type, nk.dst_tile));
                }
            }
        }

        // MIRV carrier separation -> spawns spread MIRVWarheads across target player's land!
        for (owner, dst_tile, target_player) in mirv_separations {
            self.spawn_mirv_warheads(owner, dst_tile, target_player);
        }

        // Detonate AtomBombs, HydrogenBombs, and MIRVWarheads
        for (owner, ut, dst_tile) in detonations {
            self.detonate_nuke(owner, ut, dst_tile);
        }

        self.nukes.retain(|n| n.alive);
    }

    fn spawn_mirv_warheads(&mut self, owner: PlayerId, dst_tile: TileRef, target_player: PlayerId) {
        if target_player == 0 || !self.players[target_player as usize].alive {
            return;
        }
        let target_tiles = self.collect_player_tiles(target_player);
        if target_tiles.is_empty() {
            return;
        }
        // Spread warheads across target's territory with min spread 55 scaled
        let min_spread = (55.0 * self.map.linear_scale).max(3.0) as u32;
        let max_warheads = ((350.0 * self.map.area_scale).ceil() as usize).clamp(8, 350);
        let mut chosen: Vec<TileRef> = vec![dst_tile];
        let mut attempts = 0;
        while chosen.len() < max_warheads && attempts < max_warheads * 8 {
            attempts += 1;
            let cand = target_tiles[self.rng.gen_range(0..target_tiles.len())];
            let far_enough = chosen
                .iter()
                .all(|&c| self.map.manhattan_dist(c, cand) >= min_spread);
            if far_enough {
                chosen.push(cand);
            }
        }

        let speed = rules::nuke_speed_full(self.config.ruleset, UnitType::MIRVWarhead);
        for (idx, wt) in chosen.into_iter().enumerate() {
            let id = self.next_unit_id;
            self.next_unit_id += 1;
            let wait = self.rng.gen_range(0..15);
            let flight = ((150.0 + (idx as f64) * 2.0) / speed).ceil().max(5.0) as u32;
            self.nukes.push(InFlightNuke {
                id,
                owner,
                unit_type: UnitType::MIRVWarhead,
                src_tile: dst_tile,
                dst_tile: wt,
                target_player,
                current_tile: dst_tile,
                speed,
                total_ticks: flight,
                elapsed_ticks: 0,
                wait_ticks: wait,
                targeted_by_sam: false,
                alive: true,
            });
        }
    }

    fn detonate_nuke(&mut self, _launcher: PlayerId, ut: UnitType, dst: TileRef) {
        let (inner_f, outer_f) = rules::nuke_magnitudes_full(ut);
        let inner = self.map.scaled_radius(inner_f);
        let outer = self.map.scaled_radius(outer_f);
        let inner2 = inner * inner;
        let outer2 = outer * outer;
        let ir = outer.ceil() as i32;
        let (cx, cy) = self.map.coords(dst);

        let mut impacted_by_player: HashMap<PlayerId, u32> = HashMap::new();

        for dy in -ir..=ir {
            for dx in -ir..=ir {
                let d2 = (dx * dx + dy * dy) as f64;
                if d2 > outer2 {
                    continue;
                }
                if d2 > inner2 && !self.rng.gen_bool(0.5) {
                    continue;
                }
                let nx = cx as i32 + dx;
                let ny = cy as i32 + dy;
                if nx < 0 || ny < 0 || nx >= self.map.width as i32 || ny >= self.map.height as i32 {
                    continue;
                }
                let t = self.map.tile_ref(nx as u32, ny as u32);
                if !self.map.is_land(t) {
                    continue;
                }
                let ow = self.owner(t);
                if ow != 0 {
                    *impacted_by_player.entry(ow).or_insert(0) += 1;
                    self.set_tile_owner(t, 0);
                }
                if !self.has_fallout(t) {
                    self.tile_state[t as usize] |= FALLOUT_BIT;
                    self.num_fallout_tiles += 1;
                }
            }
        }

        // Destroy structures, warships, transport boats, & trade ships within outer blast radius
        let outer2_i64 = outer2.ceil() as i64;
        for s in &mut self.structures {
            if s.alive && self.map.dist_sq(dst, s.tile) < outer2_i64 {
                s.alive = false;
                if let Some(c) = self.players[s.owner as usize].units_owned.get_mut(&s.unit_type) {
                    *c = c.saturating_sub(s.level as u32);
                }
            }
        }
        for w in &mut self.warships {
            if w.alive && self.map.dist_sq(dst, w.tile) < outer2_i64 {
                w.alive = false;
                if let Some(c) = self.players[w.owner as usize].units_owned.get_mut(&UnitType::Warship) {
                    *c = c.saturating_sub(1);
                }
            }
        }
        for b in &mut self.boats {
            if b.alive && self.map.dist_sq(dst, b.current_tile) < outer2_i64 {
                b.alive = false;
            }
        }
        for ts in &mut self.trade_ships {
            if ts.alive && self.map.dist_sq(dst, ts.current_tile) < outer2_i64 {
                ts.alive = false;
            }
        }

        // Apply exact upstream iterative nuke troop decay on player troops, active attacks, AND transport boats!
        let tile_weight = 1.0 / self.map.area_scale;
        for (pid, lost_tiles) in impacted_by_player {
            if !self.players[pid as usize].alive {
                continue;
            }
            let max_t = self.max_troops(pid);
            let before_tiles = ((self.players[pid as usize].num_tiles_owned + lost_tiles) as f64) * tile_weight;
            let virtual_lost = (lost_tiles as f64) * tile_weight;

            let cur_troops = self.players[pid as usize].troops;
            self.players[pid as usize].troops =
                rules::apply_nuke_troop_decay(ut, cur_troops, before_tiles, virtual_lost, max_t);

            for atk in &mut self.attacks {
                if atk.active && atk.attacker == pid {
                    atk.troops =
                        rules::apply_nuke_troop_decay(ut, atk.troops, before_tiles, virtual_lost, max_t);
                }
            }
            for b in &mut self.boats {
                if b.alive && b.owner == pid {
                    b.troops = rules::apply_nuke_troop_decay(
                        ut,
                        b.troops as f64,
                        before_tiles,
                        virtual_lost,
                        max_t,
                    )
                    .floor() as u64;
                }
            }
        }
    }

    fn check_win(&mut self) {
        let non_fallout = self.non_fallout_land() as u64;
        let thresh = self.config.win_threshold_tenths as u64;

        let mut best: Option<(u32, PlayerId)> = None;
        let mut alive_total = 0usize;
        let mut alive_non_bots = 0usize;
        let mut last_alive = None;

        for p in self.players.iter().skip(1) {
            if !p.alive {
                continue;
            }
            alive_total += 1;
            if p.player_type != PlayerType::Bot {
                alive_non_bots += 1;
            }
            last_alive = Some(p.id);
            if best.map_or(true, |(bt, _)| p.num_tiles_owned > bt) {
                best = Some((p.num_tiles_owned, p.id));
            }
        }

        if let Some((top_tiles, top_id)) = best {
            if (top_tiles as u64) * 1000 > non_fallout * thresh {
                self.won_by_threshold = true;
                self.finish_game(Some(top_id));
                return;
            }
        }

        // Only finish early before land threshold when literally every opponent (including Bots) is eliminated!
        if alive_total == 1 {
            if let Some(pid) = last_alive {
                self.finish_game(Some(pid));
                return;
            }
        } else if alive_non_bots == 0 {
            self.finish_game(best.map(|(_, id)| id));
            return;
        }

        if self.tick >= self.config.max_ticks {
            self.finish_game(best.map(|(_, id)| id));
        }
    }

    fn finish_game(&mut self, winner: Option<PlayerId>) {
        self.done = true;
        self.winner = winner;
        // Assign finish_place to surviving players sorted by tiles owned
        let mut survivors: Vec<(PlayerId, u32)> = self
            .players
            .iter()
            .skip(1)
            .filter(|p| p.alive && p.player_type != PlayerType::Bot)
            .map(|p| (p.id, p.num_tiles_owned))
            .collect();
        survivors.sort_by(|a, b| b.1.cmp(&a.1));
        for (rank, (pid, _)) in survivors.into_iter().enumerate() {
            if self.players[pid as usize].finish_place.is_none() {
                self.players[pid as usize].finish_place = Some((rank + 1) as u16);
            }
        }
    }

    /// Helper: compute bordering players and shared border tile count for `pid`.
    pub fn border_neighbors(&self, pid: PlayerId) -> HashMap<PlayerId, u32> {
        let mut counts: HashMap<PlayerId, u32> = HashMap::new();
        let mut nbuf = [0u32; 4];
        for &t in &self.players[pid as usize].border_tiles {
            let n = self.map.neighbors4(t, &mut nbuf);
            for &nb in &nbuf[..n] {
                if self.map.is_land(nb) {
                    let ow = self.owner(nb);
                    if ow != pid {
                        *counts.entry(ow).or_insert(0) += 1;
                    }
                }
            }
        }
        counts
    }

    /// Helper: total incoming attack troops targeting `pid` (and map by attacker).
    pub fn incoming_attacks_map(&self, pid: PlayerId) -> HashMap<PlayerId, f64> {
        let mut m = HashMap::new();
        for a in &self.attacks {
            if a.active && a.target == pid {
                *m.entry(a.attacker).or_insert(0.0) += a.troops;
            }
        }
        m
    }

    /// Helper: total outgoing attack troops from `pid` by target.
    pub fn outgoing_attacks_map(&self, pid: PlayerId) -> HashMap<PlayerId, f64> {
        let mut m = HashMap::new();
        for a in &self.attacks {
            if a.active && a.attacker == pid {
                *m.entry(a.target).or_insert(0.0) += a.troops;
            }
        }
        m
    }

    /// Helper: fraction of `target`'s border tiles that directly touch `pid` (encirclement signal!).
    pub fn encirclement_fraction(&self, pid: PlayerId, target: PlayerId) -> f32 {
        if target == 0 || !self.players[target as usize].alive {
            return 0.0;
        }
        let bt = &self.players[target as usize].border_tiles;
        if bt.is_empty() {
            return 0.0;
        }
        let mut touched = 0u32;
        let mut nbuf = [0u32; 4];
        for &t in bt {
            let n = self.map.neighbors4(t, &mut nbuf);
            for &nb in &nbuf[..n] {
                if self.owner(nb) == pid {
                    touched += 1;
                    break;
                }
            }
        }
        (touched as f32) / (bt.len() as f32)
    }

    /// Sample up to `max_samples` tiles owned by `pid` evenly across the ENTIRE owned bounding box
    /// (never biased to the top-left corner!).
    pub fn sample_owned_tiles(&self, pid: PlayerId, max_samples: usize) -> Vec<TileRef> {
        let p = &self.players[pid as usize];
        if p.num_tiles_owned == 0 || max_samples == 0 {
            return Vec::new();
        }
        let min_x = p.min_x.min(self.map.width.saturating_sub(1));
        let max_x = p.max_x.min(self.map.width.saturating_sub(1));
        let min_y = p.min_y.min(self.map.height.saturating_sub(1));
        let max_y = p.max_y.min(self.map.height.saturating_sub(1));
        if min_x > max_x || min_y > max_y {
            return p.border_tiles.iter().copied().take(max_samples).collect();
        }
        let bw = (max_x - min_x + 1) as usize;
        let bh = (max_y - min_y + 1) as usize;
        let box_area = (bw * bh).max(1);
        let stride = ((box_area as f64) / ((max_samples * 4).max(1) as f64))
            .sqrt()
            .floor()
            .max(1.0) as u32;

        let mut all = Vec::with_capacity(max_samples * 4);
        let mut y = min_y;
        while y <= max_y {
            let mut x = min_x;
            while x <= max_x {
                let tr = self.map.tile_ref(x, y);
                if self.owner(tr) == pid {
                    all.push(tr);
                }
                x = x.saturating_add(stride);
            }
            y = y.saturating_add(stride);
        }
        if all.is_empty() {
            let step = (p.border_tiles.len() / max_samples).max(1);
            return p.border_tiles.iter().copied().step_by(step).take(max_samples).collect();
        }
        if all.len() <= max_samples {
            return all;
        }
        // Evenly stride across the full empire sample
        let mut out = Vec::with_capacity(max_samples);
        let n = all.len();
        for i in 0..max_samples {
            out.push(all[(i * n) / max_samples]);
        }
        out
    }

    /// Sample owned shore tiles suitable for building a Port.
    pub fn sample_owned_shore_tiles(&self, pid: PlayerId, max_samples: usize) -> Vec<TileRef> {
        let mut out = Vec::with_capacity(max_samples);
        let step = (self.map.shore_tiles.len() / (max_samples * 4).max(1)).max(1);
        for &sh in self.map.shore_tiles.iter().step_by(step) {
            if self.owner(sh) == pid {
                let ok = match self.config.ruleset {
                    Ruleset::FrontWars => self.map.is_ocean_shore(sh),
                    Ruleset::OpenFront => true,
                };
                if ok {
                    out.push(sh);
                    if out.len() >= max_samples {
                        break;
                    }
                }
            }
        }
        if out.is_empty() {
            for &sh in &self.map.shore_tiles {
                if self.owner(sh) == pid {
                    let ok = match self.config.ruleset {
                        Ruleset::FrontWars => self.map.is_ocean_shore(sh),
                        Ruleset::OpenFront => true,
                    };
                    if ok {
                        out.push(sh);
                        if out.len() >= max_samples {
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}
