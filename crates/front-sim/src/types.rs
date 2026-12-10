use serde::{Deserialize, Serialize};
use std::collections::{BinaryHeap, HashMap, HashSet};

pub type PlayerId = u16; // 0 = Terra Nullius, 1..=4095 = players
pub type TileRef = u32;
pub type Tick = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ruleset {
    /// FrontWars.io tuned mechanics: 72% FFA win threshold (configurable),
    /// FrontWars combat/trade/train/SAM/MIRV formulas.
    FrontWars,
    /// Upstream OpenFrontIO v35+ mechanics: 80% win threshold, defender-density
    /// combat, shared Port+Factory cost pool, deterministic level-scaling SAMs,
    /// global escalating MIRV price.
    OpenFront,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlayerType {
    Human,
    Nation,
    Bot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
    Impossible,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TerrainType {
    Plains,
    Highland,
    Mountain,
    Ocean,
    Lake,
    Impassable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnitType {
    City,
    Port,
    Factory,
    DefensePost,
    MissileSilo,
    SAMLauncher,
    Warship,
    TransportShip,
    TradeShip,
    AtomBomb,
    HydrogenBomb,
    MIRV,
    MIRVWarhead,
}

impl UnitType {
    pub fn is_structure(self) -> bool {
        matches!(
            self,
            UnitType::City
                | UnitType::Port
                | UnitType::Factory
                | UnitType::DefensePost
                | UnitType::MissileSilo
                | UnitType::SAMLauncher
        )
    }

    pub fn is_upgradable(self) -> bool {
        matches!(
            self,
            UnitType::City
                | UnitType::Port
                | UnitType::Factory
                | UnitType::MissileSilo
                | UnitType::SAMLauncher
        )
    }

    pub fn is_nuke(self) -> bool {
        matches!(
            self,
            UnitType::AtomBomb | UnitType::HydrogenBomb | UnitType::MIRV | UnitType::MIRVWarhead
        )
    }

    pub fn all_structures() -> [UnitType; 6] {
        [
            UnitType::City,
            UnitType::Port,
            UnitType::Factory,
            UnitType::DefensePost,
            UnitType::MissileSilo,
            UnitType::SAMLauncher,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerBuffs {
    /// Multiplier on troop regeneration per tick (1.0 = normal, 1.5 = +50% regen)
    pub troop_growth_mult: f64,
    /// Multiplier on max troops capacity (1.0 = normal)
    pub max_troops_mult: f64,
    /// Multiplier on all gold income (1.0 = normal)
    pub gold_mult: f64,
    /// Multiplier on attacker efficiency (>1.0 = attacker loses fewer troops)
    pub attack_efficiency_mult: f64,
    /// Starting gold bonus
    pub starting_gold_bonus: u64,
}

impl Default for PlayerBuffs {
    fn default() -> Self {
        Self {
            troop_growth_mult: 1.0,
            max_troops_mult: 1.0,
            gold_mult: 1.0,
            attack_efficiency_mult: 1.0,
            starting_gold_bonus: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimConfig {
    pub ruleset: Ruleset,
    pub difficulty: Difficulty,
    /// Win threshold in tenths of a percent (720 = 72.0% FrontWars, 800 = 80.0% OpenFront)
    pub win_threshold_tenths: u32,
    pub spawn_phase_ticks: Tick,
    pub max_ticks: Tick,
    pub instant_build: bool,
    pub starting_gold: u64,
    pub gold_multiplier: f64,
    pub disable_alliances: bool,
    /// If true, skips spawn phase after initial spawns are placed (faster RL episodes)
    pub fast_spawn_phase: bool,
    /// Deterministic RNG seed
    pub seed: u64,
}

impl SimConfig {
    pub fn frontwars_default(seed: u64) -> Self {
        Self {
            ruleset: Ruleset::FrontWars,
            difficulty: Difficulty::Hard,
            win_threshold_tenths: 720, // 72.0% FrontWars FFA victory condition
            spawn_phase_ticks: 100,
            max_ticks: 4500,
            instant_build: false,
            starting_gold: 0,
            gold_multiplier: 1.0,
            disable_alliances: false,
            fast_spawn_phase: false,
            seed,
        }
    }

    pub fn openfront_default(seed: u64) -> Self {
        Self {
            ruleset: Ruleset::OpenFront,
            difficulty: Difficulty::Hard,
            win_threshold_tenths: 800, // 80.0% OpenFront FFA victory condition
            spawn_phase_ticks: 200,
            max_ticks: 4500,
            instant_build: false,
            starting_gold: 0,
            gold_multiplier: 1.0,
            disable_alliances: false,
            fast_spawn_phase: false,
            seed,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GameAction {
    /// Choose or relocate spawn during spawn phase
    Spawn { tile: TileRef },
    /// Attack Terra Nullius (target = 0) or another player (target > 0) with `troops`
    Attack { target: PlayerId, troops: u64 },
    /// Order retreat on active land attack against `target`
    CancelAttack { target: PlayerId },
    /// Launch amphibious transport boat to `dst_tile` with `troops`
    BoatAttack { dst_tile: TileRef, troops: u64 },
    /// Build a structure, warship, or launch a nuke targeting `tile`
    BuildUnit { unit_type: UnitType, tile: TileRef },
    /// Upgrade an existing structure by `unit_id`
    UpgradeStructure { unit_id: u32 },
    /// Move an owned warship to a new patrol tile
    MoveWarship { unit_id: u32, tile: TileRef },
    /// Propose or accept alliance with `target`
    AllianceRequest { target: PlayerId },
    /// Reject incoming alliance request from `requestor`
    AllianceReject { requestor: PlayerId },
    /// Break active alliance with `target` (triggers 300-tick traitor debuff)
    BreakAlliance { target: PlayerId },
    /// Toggle trade embargo against `target`
    Embargo { target: PlayerId, start: bool },
    /// Donate gold to an ally
    DonateGold { recipient: PlayerId, amount: u64 },
    /// Donate troops to an ally
    DonateTroops { recipient: PlayerId, amount: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StructureUnit {
    pub id: u32,
    pub owner: PlayerId,
    pub unit_type: UnitType,
    pub tile: TileRef,
    pub level: u16,
    pub construction_ticks_left: u16,
    /// Cooldown timestamps (launch ticks) for MissileSilo / SAMLauncher
    pub cooldown_queue: Vec<Tick>,
    /// Rejection counter for OpenFront Port pity timer
    pub trade_rejections: u16,
    /// Last tick this station spawned a train
    pub last_train_tick: Tick,
    /// Last tick upgraded (for OpenFront dynamic SAM range interpolation)
    pub upgrade_start_tick: Option<Tick>,
    pub upgrade_start_range: f64,
    pub alive: bool,
}

impl StructureUnit {
    pub fn is_under_construction(&self) -> bool {
        self.construction_ticks_left > 0
    }

    pub fn is_ready(&self) -> bool {
        self.alive && self.construction_ticks_left == 0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarshipUnit {
    pub id: u32,
    pub owner: PlayerId,
    pub tile: TileRef,
    pub patrol_tile: TileRef,
    pub health: i32,
    pub max_health: i32,
    pub veterancy: u8,
    pub vet_points: u16,
    pub last_fire_tick: Tick,
    pub retreating_to_port: Option<u32>,
    pub manual_override_until: Tick,
    pub alive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransportBoat {
    pub id: u32,
    pub owner: PlayerId,
    pub target: PlayerId,
    pub src_tile: TileRef,
    pub dst_tile: TileRef,
    pub current_tile: TileRef,
    pub troops: u64,
    pub ticks_remaining: u32,
    pub total_ticks: u32,
    pub retreating: bool,
    pub alive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeShip {
    pub id: u32,
    pub orig_owner: PlayerId,
    pub owner: PlayerId,
    pub src_port_id: u32,
    pub dst_port_id: u32,
    pub src_tile: TileRef,
    pub dst_tile: TileRef,
    pub current_tile: TileRef,
    pub dist_total: u32,
    pub ticks_traveled: u32,
    pub safe_until_tick: Tick,
    pub was_captured: bool,
    pub alive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InFlightNuke {
    pub id: u32,
    pub owner: PlayerId,
    pub unit_type: UnitType,
    pub src_tile: TileRef,
    pub dst_tile: TileRef,
    pub target_player: PlayerId,
    pub current_tile: TileRef,
    pub speed: f64,
    pub total_ticks: u32,
    pub elapsed_ticks: u32,
    pub wait_ticks: u32,
    pub targeted_by_sam: bool,
    pub alive: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeapTile {
    pub priority: f64,
    pub tile: TileRef,
}

impl Eq for HeapTile {}

impl PartialOrd for HeapTile {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

// Reverse ordering so std::collections::BinaryHeap acts as a min-heap
impl Ord for HeapTile {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .priority
            .total_cmp(&self.priority)
            .then_with(|| other.tile.cmp(&self.tile))
    }
}

#[derive(Debug, Clone)]
pub struct ActiveAttack {
    pub id: u32,
    pub attacker: PlayerId,
    pub target: PlayerId, // 0 = Terra Nullius
    pub troops: f64,
    pub tick_credit: f64,
    pub is_boat_landing: bool,
    pub retreating: bool,
    pub retreat_execute_tick: Option<Tick>,
    pub active: bool,
    pub heap: BinaryHeap<HeapTile>,
    pub border_set: HashSet<TileRef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Alliance {
    pub a: PlayerId,
    pub b: PlayerId,
    pub created_at: Tick,
    pub expires_at: Tick,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllianceRequest {
    pub from: PlayerId,
    pub to: PlayerId,
    pub created_at: Tick,
    pub expires_at: Tick,
}

#[derive(Debug, Clone)]
pub struct PlayerState {
    pub id: PlayerId,
    pub name: String,
    pub player_type: PlayerType,
    pub buffs: PlayerBuffs,
    pub alive: bool,
    pub has_spawned: bool,
    pub spawn_tile: Option<TileRef>,
    pub troops: f64,
    pub gold: u64,
    pub num_tiles_owned: u32,
    pub last_tile_change: Tick,
    pub last_cluster_calc: Tick,
    /// Dense list of tiles owned by this player that border at least one non-owned land tile
    pub border_tiles: Vec<TileRef>,
    pub border_index: HashMap<TileRef, usize>,
    /// Centroid accumulators (sum of x, sum of y of owned tiles) for O(1) centroid queries
    pub sum_x: u64,
    pub sum_y: u64,
    /// Bounding box updated conservatively / refreshed on cluster pass
    pub min_x: u32,
    pub max_x: u32,
    pub min_y: u32,
    pub max_y: u32,
    /// Units constructed counters (for escalating cost formula `min(owned, constructed)`)
    pub units_constructed: HashMap<UnitType, u32>,
    /// Units owned level-sum cache per type
    pub units_owned: HashMap<UnitType, u32>,
    /// Traitor expiry tick (traitor while current_tick < traitor_until)
    pub traitor_until: Tick,
    /// Diplomacy relations in [-100.0, 100.0]
    pub relations: HashMap<PlayerId, f64>,
    /// Embargoed players -> optional temporary expiry tick (None = permanent)
    pub embargoes: HashMap<PlayerId, Option<Tick>>,
    /// Cooldowns
    pub last_alliance_req_tick: HashMap<PlayerId, Tick>,
    pub last_donate_tick: Tick,
    /// Stats tracking
    pub attacks_sent: u64,
    pub total_gold_earned: u64,
    pub total_tiles_conquered: u64,
    pub players_conquered: u32,
    pub nukes_launched: u32,
    pub death_tick: Option<Tick>,
    pub finish_place: Option<u16>,
    /// Nation strength multiplier (used in FrontWars ruleset)
    pub nation_strength: f64,
    /// Optional authoritative live-engine overrides (None in headless sim; set by front-live-client)
    pub live_max_troops: Option<f64>,
    pub live_troop_regen: Option<f64>,
    pub live_spawn_immune: Option<bool>,
    pub live_friendly_ids: HashSet<PlayerId>,
}

impl PlayerState {
    pub fn new(id: PlayerId, name: String, player_type: PlayerType, buffs: PlayerBuffs) -> Self {
        Self {
            id,
            name,
            player_type,
            buffs,
            alive: false,
            has_spawned: false,
            spawn_tile: None,
            troops: 0.0,
            gold: 0,
            num_tiles_owned: 0,
            last_tile_change: 0,
            last_cluster_calc: 0,
            border_tiles: Vec::new(),
            border_index: HashMap::new(),
            sum_x: 0,
            sum_y: 0,
            min_x: u32::MAX,
            max_x: 0,
            min_y: u32::MAX,
            max_y: 0,
            units_constructed: HashMap::new(),
            units_owned: HashMap::new(),
            traitor_until: 0,
            relations: HashMap::new(),
            embargoes: HashMap::new(),
            last_alliance_req_tick: HashMap::new(),
            last_donate_tick: 0,
            attacks_sent: 0,
            total_gold_earned: 0,
            total_tiles_conquered: 0,
            players_conquered: 0,
            nukes_launched: 0,
            death_tick: None,
            finish_place: None,
            nation_strength: 1.0,
            live_max_troops: None,
            live_troop_regen: None,
            live_spawn_immune: None,
            live_friendly_ids: HashSet::new(),
        }
    }

    pub fn is_traitor(&self, tick: Tick) -> bool {
        tick < self.traitor_until
    }

    pub fn centroid(&self) -> (f64, f64) {
        if self.num_tiles_owned == 0 {
            (0.0, 0.0)
        } else {
            (
                self.sum_x as f64 / self.num_tiles_owned as f64,
                self.sum_y as f64 / self.num_tiles_owned as f64,
            )
        }
    }

    pub fn add_border_tile(&mut self, tile: TileRef) {
        if !self.border_index.contains_key(&tile) {
            let idx = self.border_tiles.len();
            self.border_tiles.push(tile);
            self.border_index.insert(tile, idx);
        }
    }

    pub fn remove_border_tile(&mut self, tile: TileRef) {
        if let Some(idx) = self.border_index.remove(&tile) {
            let last_idx = self.border_tiles.len() - 1;
            self.border_tiles.swap_remove(idx);
            if idx < last_idx {
                let moved = self.border_tiles[idx];
                self.border_index.insert(moved, idx);
            }
        }
    }

    pub fn owned_count(&self, ut: UnitType) -> u32 {
        *self.units_owned.get(&ut).unwrap_or(&0)
    }

    pub fn constructed_count(&self, ut: UnitType) -> u32 {
        *self.units_constructed.get(&ut).unwrap_or(&0)
    }

    pub fn relation(&self, other: PlayerId) -> f64 {
        *self.relations.get(&other).unwrap_or(&0.0)
    }

    pub fn update_relation(&mut self, other: PlayerId, delta: f64) {
        let cur = self.relation(other);
        let next = (cur + delta).clamp(-100.0, 100.0);
        self.relations.insert(other, next);
    }

    pub fn decay_relations(&mut self) {
        self.relations.retain(|_, v| {
            if v.abs() < 0.1 {
                false
            } else {
                if *v > 0.0 {
                    *v = (*v - 0.05).max(0.0);
                } else {
                    *v = (*v + 0.05).min(0.0);
                }
                true
            }
        });
    }
}
