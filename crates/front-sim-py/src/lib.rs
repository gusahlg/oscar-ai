use front_ai_core::{
    execute_strategy_decision_with_state, extract_start_features_from_sim,
    extract_strategy_obs_with_state, grandmaster_teacher_decision, heuristic_score_candidates,
    AgentRuntimeState, FrontAiAgent, SamplingConfig, StartLocationNet, StrategyDecision,
    StrategyNet, StrategyObs, ENTITY_DIM, GLOBAL_DIM, MAP_CH, MAP_GRID, MAX_ENTITIES,
    NUM_ECON_ACTIONS, NUM_MIL_ACTIONS, NUM_RATIO_ACTIONS, NUM_SPECIAL_ACTIONS, START_CANDIDATES,
    START_GRID, START_LOCAL_DIM, START_MAP_CH,
};
use front_sim::{
    Difficulty, GameMap, GameSim, OpponentStyle, PlayerBuffs, PlayerId, PlayerType, Ruleset,
    ScriptedBot, SimConfig, UnitType,
};
use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Copy)]
enum RulesetMode {
    FrontWars,
    OpenFront,
    Mixed,
}

fn parse_ruleset_mode(s: &str) -> RulesetMode {
    if s.eq_ignore_ascii_case("mixed") || s.eq_ignore_ascii_case("dual") {
        RulesetMode::Mixed
    } else if s.eq_ignore_ascii_case("openfront") {
        RulesetMode::OpenFront
    } else {
        RulesetMode::FrontWars
    }
}

fn parse_ruleset(s: &str) -> Ruleset {
    if s.eq_ignore_ascii_case("openfront") {
        Ruleset::OpenFront
    } else {
        Ruleset::FrontWars
    }
}

fn load_map_pool_scaled(
    map_dirs: &[String],
    variant: &str,
    max_dim: Option<u32>,
    include_proc: usize,
    include_compact_ref: bool,
    seed: u64,
) -> PyResult<Vec<Arc<GameMap>>> {
    let mut pool = Vec::new();
    for d in map_dirs {
        let p = Path::new(d);
        if !p.exists() {
            return Err(PyRuntimeError::new_err(format!("Map directory does not exist: {}", d)));
        }
        let m_norm = GameMap::load_from_dir_with_ref(p, variant, max_dim, false)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to load map {}: {}", d, e)))?;
        pool.push(Arc::new(m_norm));
        if include_compact_ref {
            let m_comp = GameMap::load_from_dir_with_ref(p, variant, max_dim, true)
                .map_err(|e| PyRuntimeError::new_err(format!("Failed to load compact map {}: {}", d, e)))?;
            pool.push(Arc::new(m_comp));
        }
    }
    let dim_w = max_dim.unwrap_or(160).min(200);
    let dim_h = ((dim_w as f64) * 0.65).round() as u32;
    for i in 0..include_proc {
        let mut pm = GameMap::generate_procedural(
            dim_w,
            dim_h,
            seed.wrapping_add(i as u64 * 7919),
        );
        if include_compact_ref && i % 2 == 1 {
            pm.is_compact_scale = true;
        }
        pool.push(Arc::new(pm));
    }
    if pool.is_empty() {
        return Err(PyRuntimeError::new_err("Empty map_pool: pass valid map_dirs or include_proc > 0"));
    }
    Ok(pool)
}

/// Bounded potential function Φ(s) ∈ [0, 1] for Ng et al. potential-based reward shaping `γΦ(s') - Φ(s)`.
/// - Smooth concave land curve (`0.55*x + 0.45*smoothed_sqrt(x)`) gives strong snowball signal
///   from opening expansion through closing out 72%/80% world domination.
/// - Counts ALL active deployed forces (`home + active_attacks + active_boats`) symmetrically for both
///   agent and enemies so launching PvP attacks or overseas amphibious invasions NEVER incurs an
///   artificial negative shaping spike!
/// - Non-saturating economic scaling `E / (E + 55)` with zero SAM/Silo level clamps + SAM coverage bonus!
fn compute_potential(sim: &GameSim, pid: PlayerId) -> f32 {
    let p = &sim.players[pid as usize];
    if !p.alive {
        return 0.0;
    }
    let non_fallout = sim.non_fallout_land().max(1) as f64;
    let win_frac = (sim.config.win_threshold_tenths as f64) / 1000.0;
    let land_lin = ((p.num_tiles_owned as f64) / non_fallout / win_frac).clamp(0.0, 1.0);
    const EPS: f64 = 0.001;
    let sqrt_eps = EPS.sqrt();
    let land_sqrt = ((land_lin + EPS).sqrt() - sqrt_eps) / ((1.0 + EPS).sqrt() - sqrt_eps);
    let land_prog = 0.55 * land_lin + 0.45 * land_sqrt;

    // Symmetric total-force accounting (home + active attacks + active transport boats) -> ZERO attack penalty!
    let mut deployed_by_player = vec![0.0f64; sim.players.len()];
    for a in &sim.attacks {
        if a.active && !a.retreating && (a.attacker as usize) < deployed_by_player.len() {
            deployed_by_player[a.attacker as usize] += a.troops;
        }
    }
    for b in &sim.boats {
        if b.alive && !b.retreating && (b.owner as usize) < deployed_by_player.len() {
            deployed_by_player[b.owner as usize] += b.troops as f64;
        }
    }
    let my_total_troops = p.troops + deployed_by_player[pid as usize];

    let max_enemy_troops = sim
        .players
        .iter()
        .skip(1)
        .filter(|q| q.alive && q.id != pid && q.player_type != PlayerType::Bot && !sim.is_allied(pid, q.id))
        .map(|q| q.troops + deployed_by_player[q.id as usize])
        .fold(1.0f64, f64::max);
    let troop_pot = (my_total_troops / (my_total_troops + max_enemy_troops + 1.0)).clamp(0.0, 1.0);

    // Smooth non-saturating economic & nuclear-defense scaling (NO clamps on SAMs/Silos/Factories!)
    let my_econ = (p.owned_count(UnitType::City) as f64) * 1.0
        + (p.owned_count(UnitType::Port) as f64) * 1.3
        + (p.owned_count(UnitType::Factory) as f64) * 2.0
        + (p.owned_count(UnitType::SAMLauncher) as f64) * 3.5
        + (p.owned_count(UnitType::MissileSilo) as f64) * 3.0
        + (p.owned_count(UnitType::Warship) as f64) * 1.5;
    let econ_raw = (my_econ / (my_econ + 55.0)).clamp(0.0, 1.0);

    // Value-weighted SAM coverage bonus when enemies field Silos or we have substantial economy
    let mut any_enemy_silo = false;
    let mut my_sams: Vec<(u32, i64)> = Vec::new();
    for s in &sim.structures {
        if !s.alive {
            continue;
        }
        if s.owner == pid {
            if s.is_ready() && s.unit_type == UnitType::SAMLauncher {
                let r = sim
                    .map
                    .scaled_radius(front_sim::rules::sam_range_full(sim.config.ruleset, s.level));
                my_sams.push((s.tile, (r * r) as i64));
            }
        } else if s.unit_type == UnitType::MissileSilo && !sim.is_allied(pid, s.owner) {
            any_enemy_silo = true;
        }
    }
    let econ_prog = if any_enemy_silo || my_econ >= 12.0 {
        let mut tot_w = 0.0f64;
        let mut cov_w = 0.0f64;
        for s in &sim.structures {
            if !s.alive || s.owner != pid {
                continue;
            }
            let w = match s.unit_type {
                UnitType::City => 2.0 * (s.level as f64),
                UnitType::MissileSilo => 2.5 * (s.level as f64),
                UnitType::Factory | UnitType::Port => 1.5 * (s.level as f64),
                _ => 0.0,
            };
            if w > 0.0 {
                tot_w += w;
                if my_sams.iter().any(|&(st, r2)| sim.map.dist_sq(st, s.tile) <= r2) {
                    cov_w += w;
                }
            }
        }
        let cov_frac = if tot_w > 0.0 { (cov_w / tot_w).clamp(0.0, 1.0) } else { 0.0 };
        0.78 * econ_raw + 0.22 * cov_frac
    } else {
        econ_raw
    };

    (0.68 * land_prog + 0.12 * troop_pot + 0.20 * econ_prog) as f32
}

#[derive(Debug, Clone, Copy, Default)]
struct EpisodeTelemetry {
    episodes: u64,
    wins: u64,
    conquest_wins: u64,
    factories_built: u64,
    sams_built: u64,
    silos_built: u64,
    atoms_fired: u64,
    hydro_fired: u64,
    mirv_fired: u64,
    reserves_started: u64,
    reserves_completed: u64,
    reserves_cancelled: u64,
    gh_eps: u64,
    gh_wins: u64,
    exp_eps: u64,
    exp_wins: u64,
    buff_eps: u64,
    buff_wins: u64,
    league_eps: u64,
    league_wins: u64,
    crowded_eps: u64,
    crowded_wins: u64,
    friends_eps: u64,
    friends_wins: u64,
    punisher_eps: u64,
    punisher_wins: u64,
}

impl EpisodeTelemetry {
    fn merge(&mut self, other: &Self) {
        self.episodes += other.episodes;
        self.wins += other.wins;
        self.conquest_wins += other.conquest_wins;
        self.factories_built += other.factories_built;
        self.sams_built += other.sams_built;
        self.silos_built += other.silos_built;
        self.atoms_fired += other.atoms_fired;
        self.hydro_fired += other.hydro_fired;
        self.mirv_fired += other.mirv_fired;
        self.reserves_started += other.reserves_started;
        self.reserves_completed += other.reserves_completed;
        self.reserves_cancelled += other.reserves_cancelled;
        self.gh_eps += other.gh_eps;
        self.gh_wins += other.gh_wins;
        self.exp_eps += other.exp_eps;
        self.exp_wins += other.exp_wins;
        self.buff_eps += other.buff_eps;
        self.buff_wins += other.buff_wins;
        self.league_eps += other.league_eps;
        self.league_wins += other.league_wins;
        self.crowded_eps += other.crowded_eps;
        self.crowded_wins += other.crowded_wins;
        self.friends_eps += other.friends_eps;
        self.friends_wins += other.friends_wins;
        self.punisher_eps += other.punisher_eps;
        self.punisher_wins += other.punisher_wins;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LobbyFamily {
    GoodHuman,
    ExpertUnbuffed,
    ExpertBuffed,
    LeagueMixed,
    CrowdedNations,
    FriendsAndNations,
    PunisherFriends,
}

enum OpponentController {
    Scripted(ScriptedBot),
    LeaguePolicy {
        player_id: PlayerId,
        net: Arc<StrategyNet>,
        state: AgentRuntimeState,
        cadence: u32,
        offset: u32,
    },
}

struct SingleEnv {
    sim: GameSim,
    agent_id: PlayerId,
    agent_state: AgentRuntimeState,
    last_obs: StrategyObs,
    lobby_family: LobbyFamily,
    initial_humans: usize,
    opponents: Vec<OpponentController>,
    prev_potential: f32,
    decision_ticks: u32,
    rng: ChaCha8Rng,
    episode_count: u64,
    last_won: bool,
    last_place: u16,
    telemetry: EpisodeTelemetry,
}

impl SingleEnv {
    #[allow(clippy::too_many_arguments)]
    fn new(
        map_pool: &[Arc<GameMap>],
        ruleset: RulesetMode,
        curriculum_tier: u8,
        opponent_buff: f64,
        num_humans: usize,
        num_bots: usize,
        decision_ticks: u32,
        max_ticks: u32,
        start_net: Option<&StartLocationNet>,
        league_nets: &[Arc<StrategyNet>],
        seed: u64,
    ) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (sim, agent_id, initial_humans, opponents, lobby_family) = build_episode(
            map_pool,
            None,
            ruleset,
            curriculum_tier,
            opponent_buff,
            true,
            num_humans,
            num_bots,
            max_ticks,
            start_net,
            league_nets,
            &mut rng,
        );
        let mut agent_state = AgentRuntimeState::default();
        let last_obs = extract_strategy_obs_with_state(&sim, agent_id, &mut agent_state);
        let prev_potential = compute_potential(&sim, agent_id);
        Self {
            sim,
            agent_id,
            agent_state,
            last_obs,
            lobby_family,
            initial_humans,
            opponents,
            prev_potential,
            decision_ticks,
            rng,
            episode_count: 0,
            last_won: false,
            last_place: 1,
            telemetry: EpisodeTelemetry::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        map_pool: &[Arc<GameMap>],
        ruleset: RulesetMode,
        curriculum_tier: u8,
        opponent_buff: f64,
        num_humans: usize,
        num_bots: usize,
        max_ticks: u32,
        start_net: Option<&StartLocationNet>,
        league_nets: &[Arc<StrategyNet>],
    ) {
        self.episode_count += 1;
        let (sim, agent_id, initial_humans, opponents, lobby_family) = build_episode(
            map_pool,
            None,
            ruleset,
            curriculum_tier,
            opponent_buff,
            true,
            num_humans,
            num_bots,
            max_ticks,
            start_net,
            league_nets,
            &mut self.rng,
        );
        self.sim = sim;
        self.agent_id = agent_id;
        self.agent_state.reset();
        self.lobby_family = lobby_family;
        self.initial_humans = initial_humans;
        self.opponents = opponents;
        self.last_obs = extract_strategy_obs_with_state(&self.sim, self.agent_id, &mut self.agent_state);
        self.prev_potential = compute_potential(&self.sim, self.agent_id);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_decision(
        &mut self,
        mil: usize,
        ratio: usize,
        econ: usize,
        special: usize,
        gamma: f32,
        shaping_coef: f32,
        map_pool: &[Arc<GameMap>],
        ruleset: RulesetMode,
        curriculum_tier: u8,
        opponent_buff: f64,
        num_humans: usize,
        num_bots: usize,
        max_ticks: u32,
        start_net: Option<&StartLocationNet>,
        league_nets: &[Arc<StrategyNet>],
    ) -> (StrategyObs, f32, bool, bool, u16) {
        let dec = StrategyDecision {
            mil_action: mil,
            ratio_action: ratio,
            econ_action: econ,
            special_action: special,
            value: 0.0,
        };
        // Use cached `self.last_obs` directly (eliminates 2x duplicate extract_strategy_obs per step!)
        execute_strategy_decision_with_state(
            &mut self.sim,
            self.agent_id,
            &self.last_obs,
            dec,
            &mut self.agent_state,
        );

        let ep_dt = if self.decision_ticks == 0 {
            if self.episode_count % 2 == 0 { 4 } else { 6 }
        } else {
            self.decision_ticks
        };
        for _ in 0..ep_dt {
            if self.sim.done || !self.sim.players[self.agent_id as usize].alive {
                break;
            }
            for opp in &mut self.opponents {
                match opp {
                    OpponentController::Scripted(bot) => bot.act(&mut self.sim),
                    OpponentController::LeaguePolicy {
                        player_id,
                        net,
                        state,
                        cadence,
                        offset,
                    } => {
                        let pid = *player_id;
                        if self.sim.players[pid as usize].alive
                            && (self.sim.tick + *offset) % *cadence == 0
                        {
                            let o = extract_strategy_obs_with_state(&self.sim, pid, state);
                            let d = net.select_with_config(&o, SamplingConfig::alphastar(), &mut self.rng);
                            execute_strategy_decision_with_state(&mut self.sim, pid, &o, d, state);
                        }
                    }
                }
            }
            self.sim.step_tick();
        }

        let agent_dead = !self.sim.players[self.agent_id as usize].alive;
        let done = self.sim.done || agent_dead;
        let new_pot = if done {
            0.0
        } else {
            compute_potential(&self.sim, self.agent_id)
        };
        let mut reward = shaping_coef * (gamma * new_pot - self.prev_potential);
        self.prev_potential = new_pot;

        let mut won = false;
        let mut place = 1u16;
        if done {
            won = self.sim.winner == Some(self.agent_id);
            let conquest = won && self.sim.won_by_threshold;
            place = self.sim.players[self.agent_id as usize]
                .finish_place
                .unwrap_or_else(|| {
                    if won {
                        1
                    } else {
                        let my_t = self.sim.players[self.agent_id as usize].num_tiles_owned;
                        let better = self
                            .sim
                            .players
                            .iter()
                            .skip(1)
                            .filter(|q| {
                                q.alive
                                    && q.player_type != PlayerType::Bot
                                    && q.num_tiles_owned > my_t
                            })
                            .count();
                        (better + 1) as u16
                    }
                });

            // Conquest-First Terminal Utility (ELIMINATES passive timeout-win turtling!):
            // - TRUE WORLD DOMINATION (hitting 72%/80% threshold OR sole remaining non-bot survivor): +3.20..+3.60!
            // - Passive timeout at max_ticks while other non-bots remain alive: ONLY +0.15 * land_prog (#1)
            //   or +0.08 * land_prog (#2..N) — strictly dominated 25x by actually conquering the map!
            // - Defeat (killed): 0.0 (+ tiny 0.05 * rank_frac in crowded lobbies for early survival gradient).
            let alive_other_non_bots = self
                .sim
                .players
                .iter()
                .skip(1)
                .filter(|q| q.alive && q.id != self.agent_id && q.player_type != PlayerType::Bot)
                .count();
            let total_elimination_win = !agent_dead && alive_other_non_bots == 0 && won;
            let true_conquest = conquest || total_elimination_win;

            let non_fallout = self.sim.non_fallout_land().max(1) as f32;
            let win_frac = (self.sim.config.win_threshold_tenths as f32 / 1000.0).max(0.1);
            let land_prog = ((self.sim.players[self.agent_id as usize].num_tiles_owned as f32)
                / non_fallout
                / win_frac)
                .clamp(0.0, 1.0);

            if true_conquest {
                let speed = 1.0
                    - (self.sim.tick as f32 / self.sim.config.max_ticks.max(1) as f32)
                        .clamp(0.0, 1.0);
                reward += 3.20 + 0.40 * speed;
            } else if !agent_dead {
                // Survived to timeout WITHOUT closing out world domination — small progress credit ONLY!
                reward += if won {
                    0.15 * land_prog
                } else {
                    0.08 * land_prog
                };
            } else if matches!(
                self.lobby_family,
                LobbyFamily::CrowdedNations
                    | LobbyFamily::FriendsAndNations
                    | LobbyFamily::PunisherFriends
            ) && self.initial_humans > 1
            {
                let denom = (self.initial_humans.saturating_sub(1)).max(1) as f32;
                let rank_frac = (1.0 - ((place.saturating_sub(1) as f32) / denom)).clamp(0.0, 1.0);
                reward += 0.05 * rank_frac;
            }

            // Record episode telemetry before reset
            self.telemetry.episodes += 1;
            if won {
                self.telemetry.wins += 1;
            }
            if true_conquest {
                self.telemetry.conquest_wins += 1;
            }
            self.telemetry.factories_built += self.agent_state.factories_built as u64;
            self.telemetry.sams_built += self.agent_state.sams_built as u64;
            self.telemetry.silos_built += self.agent_state.silos_built as u64;
            self.telemetry.atoms_fired += self.agent_state.atoms_fired as u64;
            self.telemetry.hydro_fired += self.agent_state.hydro_fired as u64;
            self.telemetry.mirv_fired += self.agent_state.mirv_fired as u64;
            self.telemetry.reserves_started += self.agent_state.reserves_started as u64;
            self.telemetry.reserves_completed += self.agent_state.reserves_completed as u64;
            self.telemetry.reserves_cancelled += self.agent_state.reserves_cancelled as u64;
            match self.lobby_family {
                LobbyFamily::GoodHuman => {
                    self.telemetry.gh_eps += 1;
                    if won {
                        self.telemetry.gh_wins += 1;
                    }
                }
                LobbyFamily::ExpertUnbuffed => {
                    self.telemetry.exp_eps += 1;
                    if won {
                        self.telemetry.exp_wins += 1;
                    }
                }
                LobbyFamily::ExpertBuffed => {
                    self.telemetry.buff_eps += 1;
                    if won {
                        self.telemetry.buff_wins += 1;
                    }
                }
                LobbyFamily::LeagueMixed => {
                    self.telemetry.league_eps += 1;
                    if won {
                        self.telemetry.league_wins += 1;
                    }
                }
                LobbyFamily::CrowdedNations => {
                    self.telemetry.crowded_eps += 1;
                    if won {
                        self.telemetry.crowded_wins += 1;
                    }
                }
                LobbyFamily::FriendsAndNations => {
                    self.telemetry.friends_eps += 1;
                    if won {
                        self.telemetry.friends_wins += 1;
                    }
                }
                LobbyFamily::PunisherFriends => {
                    self.telemetry.punisher_eps += 1;
                    if won {
                        self.telemetry.punisher_wins += 1;
                    }
                }
            }

            self.last_won = won;
            self.last_place = place;

            self.reset(
                map_pool,
                ruleset,
                curriculum_tier,
                opponent_buff,
                num_humans,
                num_bots,
                max_ticks,
                start_net,
                league_nets,
            );
            return (self.last_obs.clone(), reward, done, won, place);
        }

        let next_obs =
            extract_strategy_obs_with_state(&self.sim, self.agent_id, &mut self.agent_state);
        self.last_obs = next_obs.clone();
        (next_obs, reward, done, won, place)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_episode(
    map_pool: &[Arc<GameMap>],
    fixed_map_idx: Option<usize>,
    ruleset_mode: RulesetMode,
    curriculum_tier: u8,
    opponent_buff: f64,
    randomize_buff: bool,
    num_humans: usize,
    num_bots: usize,
    max_ticks: u32,
    start_net: Option<&StartLocationNet>,
    league_nets: &[Arc<StrategyNet>],
    rng: &mut ChaCha8Rng,
) -> (GameSim, PlayerId, usize, Vec<OpponentController>, LobbyFamily) {
    let map = match fixed_map_idx {
        Some(idx) => map_pool[idx % map_pool.len()].clone(),
        None => map_pool[rng.gen_range(0..map_pool.len())].clone(),
    };
    let ep_seed: u64 = rng.gen();
    let mut cfg = match ruleset_mode {
        RulesetMode::FrontWars => SimConfig::frontwars_default(ep_seed),
        RulesetMode::OpenFront => {
            let mut c = SimConfig::openfront_default(ep_seed);
            // In training, mix 30% FrontWars-72% win threshold so OpenFront weights shine on live 72% lobbies too!
            if randomize_buff && rng.gen_bool(0.30) {
                c.win_threshold_tenths = 720;
            }
            c
        }
        RulesetMode::Mixed => {
            if rng.gen_bool(0.5) {
                SimConfig::frontwars_default(ep_seed)
            } else {
                let mut c = SimConfig::openfront_default(ep_seed);
                if rng.gen_bool(0.5) {
                    c.win_threshold_tenths = 720;
                }
                c
            }
        }
    };
    cfg.max_ticks = max_ticks;
    cfg.fast_spawn_phase = true;

    let effective_humans = if num_humans == 0 {
        // Stratified training distribution biased toward 6p FFA: 15% 1v1, 30% 4p, 55% 6p
        let r = rng.gen_range(0..20);
        if r < 3 {
            2
        } else if r < 9 {
            4
        } else {
            6
        }
    } else {
        num_humans
    };

    // Sample EXPLICIT benchmark-matching lobby family first (ZERO league dilution inside pure suites!)
    // Includes realistic `CrowdedNations` (18-32 Nations + 14-24 Bots) AND `FriendsAndNations`
    // (16-28 Nations + 12-18 Bots + 1-5 Human Friends/Experts/League policies) across all 4 difficulties!
    let (lobby_family, ep_buff, league_slot_prob) = if !randomize_buff {
        // Exact evaluation mode:
        // tier 1 = GoodHuman, tier 2 = Expert, tier 3 = Buffed Expert,
        // tier 4 = CrowdedNations (buff <=0.6 Easy, <=0.9 Medium, <1.2 Hard, >=1.2 Impossible),
        // tier 5 = FriendsAndNations (Crowded Nations + Bots + Human Expert friends!),
        // tier 6 = PunisherFriends (Nations + Bots + fast Counter-Puncher/Factory/Nuker rivals!)
        let fam = if curriculum_tier == 6 {
            LobbyFamily::PunisherFriends
        } else if curriculum_tier == 5 {
            LobbyFamily::FriendsAndNations
        } else if curriculum_tier == 4 {
            LobbyFamily::CrowdedNations
        } else if curriculum_tier == 1 {
            LobbyFamily::GoodHuman
        } else if curriculum_tier >= 3 && opponent_buff > 1.0 {
            LobbyFamily::ExpertBuffed
        } else {
            LobbyFamily::ExpertUnbuffed
        };
        let b = if curriculum_tier == 3 && opponent_buff > 1.0 {
            opponent_buff
        } else {
            1.0
        };
        (fam, b, 0.0)
    } else if curriculum_tier < 2 {
        let r = rng.gen_range(0..100);
        if r < 30 {
            (LobbyFamily::CrowdedNations, 1.0, 0.0)
        } else if r < 55 {
            (LobbyFamily::FriendsAndNations, 1.0, 0.0)
        } else if r < 75 {
            (LobbyFamily::PunisherFriends, 1.0, 0.0)
        } else {
            (LobbyFamily::GoodHuman, 1.0, 0.0)
        }
    } else {
        let r = rng.gen_range(0..100);
        if r < 28 {
            // 28% REAL-SERVER CROWDED NATIONS + BOTS lobbies (70% Hard/Impossible!)
            (LobbyFamily::CrowdedNations, 1.0, 0.0)
        } else if r < 50 {
            // 22% REAL-SERVER FRIENDS + NATIONS + BOTS lobbies
            (LobbyFamily::FriendsAndNations, 1.0, if !league_nets.is_empty() { 0.30 } else { 0.0 })
        } else if r < 70 {
            // 20% HUMAN-LIKE COUNTER-PUNCHER + FACTORY-BOOM + NUKER FRIENDS lobbies!
            (LobbyFamily::PunisherFriends, 1.0, 0.0)
        } else if r < 78 {
            // 8% PURE GoodHuman lobbies (2p/4p/6p)
            (LobbyFamily::GoodHuman, 1.0, 0.0)
        } else if r < 86 {
            // 8% PURE Unbuffed All-6-Expert lobbies (2p/4p/6p)
            (LobbyFamily::ExpertUnbuffed, 1.0, 0.0)
        } else if r < 94 {
            // 8% PURE Buffed All-6-Expert lobbies with explicit mass at 1.15x and 1.20x!
            if curriculum_tier >= 3 && opponent_buff > 1.0 {
                let b_roll = rng.gen_range(0..10);
                let b = if b_roll < 3 && opponent_buff >= 1.15 {
                    1.15
                } else if b_roll < 6 && opponent_buff >= 1.20 {
                    1.20
                } else {
                    rng.gen_range(1.06..=opponent_buff)
                };
                (LobbyFamily::ExpertBuffed, b, 0.0)
            } else {
                (LobbyFamily::ExpertUnbuffed, 1.0, 0.0)
            }
        } else if !league_nets.is_empty() {
            // 6% League Self-Play / Mixed Elite lobbies
            let b = if curriculum_tier >= 3 && opponent_buff > 1.0 {
                rng.gen_range(1.0..=opponent_buff)
            } else {
                1.0
            };
            (LobbyFamily::LeagueMixed, b, 0.50)
        } else {
            (LobbyFamily::ExpertUnbuffed, 1.0, 0.0)
        }
    };

    // For CrowdedNations, FriendsAndNations & PunisherFriends, sample realistic server difficulties (70% Hard/Impossible!)
    if matches!(
        lobby_family,
        LobbyFamily::CrowdedNations | LobbyFamily::FriendsAndNations | LobbyFamily::PunisherFriends
    ) {
        cfg.difficulty = if !randomize_buff {
            if opponent_buff >= 1.2 {
                Difficulty::Impossible
            } else if opponent_buff > 0.9 {
                Difficulty::Hard
            } else if opponent_buff > 0.6 {
                Difficulty::Medium
            } else {
                Difficulty::Easy
            }
        } else {
            match rng.gen_range(0..20) {
                0..=1 => Difficulty::Easy,       // 10%
                2..=5 => Difficulty::Medium,     // 20%
                6..=14 => Difficulty::Hard,      // 45%
                _ => Difficulty::Impossible,     // 25%
            }
        };
    }

    // Disable alliances in 25% of Expert training games so the agent never leans on diplomatic peace cheese
    if randomize_buff
        && matches!(
            lobby_family,
            LobbyFamily::ExpertUnbuffed | LobbyFamily::ExpertBuffed
        )
        && rng.gen_bool(0.25)
    {
        cfg.disable_alliances = true;
    }

    let mut sim = GameSim::new(map.clone(), cfg);
    let agent_id = sim.add_player("FrontAI", PlayerType::Human, PlayerBuffs::default());

    let mut opponents = Vec::new();
    let mut experts = OpponentStyle::expert_archetypes().to_vec();
    for i in (1..experts.len()).rev() {
        let j = rng.gen_range(0..=i);
        experts.swap(i, j);
    }

    if matches!(
        lobby_family,
        LobbyFamily::CrowdedNations | LobbyFamily::FriendsAndNations | LobbyFamily::PunisherFriends
    ) {
        let is_friends = lobby_family == LobbyFamily::FriendsAndNations;
        let is_punisher = lobby_family == LobbyFamily::PunisherFriends;
        let manifest_n = map.nations.len();
        // Match real `@openfront/engine` Singleplayer (`nationPickForGame` = ALL manifest Nations:
        // Pangaea=29, World=70, Europe=52, Africa=72!) in eval and 75% of training, plus 25% public-Compact
        // subset lobbies (~1/3 manifest, shuffled!) so Titan dominates BOTH Singleplayer & multiplayer lobbies!
        let num_nations = if !randomize_buff {
            if is_punisher {
                manifest_n.clamp(16, 32)
            } else {
                manifest_n.max(18).min(76)
            }
        } else if is_punisher {
            if manifest_n > 0 {
                let lo = (manifest_n / 3).clamp(12, 24);
                let hi = manifest_n.clamp(lo, 40);
                rng.gen_range(lo..=hi)
            } else {
                rng.gen_range(14..=24)
            }
        } else if manifest_n > 0 && rng.gen_bool(0.75) {
            manifest_n.min(76)
        } else if manifest_n > 0 {
            let lo = (manifest_n / 4).clamp(10, 22);
            let hi = (manifest_n / 2).clamp(lo, 36);
            rng.gen_range(lo..=hi)
        } else {
            rng.gen_range(18..=32)
        };
        let extra_human_rivals = if !randomize_buff {
            if is_punisher {
                num_humans.max(4)
            } else if is_friends {
                num_humans.max(3)
            } else {
                0usize
            }
        } else if is_punisher {
            rng.gen_range(3..=5)
        } else if is_friends {
            rng.gen_range(1..=5)
        } else {
            0usize
        };
        let crowded_bots = if !randomize_buff {
            if is_punisher {
                num_bots.max(16)
            } else {
                num_bots.max(22)
            }
        } else if is_punisher {
            rng.gen_range(14..=22)
        } else if is_friends {
            rng.gen_range(16..=25)
        } else {
            rng.gen_range(18..=28)
        };

        // Shuffle manifest nation indices when picking a subset so every geographic region is represented fairly!
        let mut nation_order: Vec<usize> = (0..manifest_n).collect();
        if num_nations < manifest_n {
            for i in (1..nation_order.len()).rev() {
                let j = rng.gen_range(0..=i);
                nation_order.swap(i, j);
            }
        }

        let mut nation_spawn_coords: Vec<(PlayerId, Option<u32>)> = Vec::new();
        for i in 0..num_nations {
            let (n_name, coord_tile, strength) = if i < nation_order.len() {
                let mn = &map.nations[nation_order[i]];
                let t = map.tile_ref(mn.x.min(map.width - 1), mn.y.min(map.height - 1));
                (mn.name.clone(), Some(t), mn.strength)
            } else {
                (format!("Nation_{}", i), None, 1.0)
            };
            let pid = sim.add_player(n_name, PlayerType::Nation, PlayerBuffs::default());
            sim.players[pid as usize].nation_strength = strength;
            let mut nbot = ScriptedBot::new(pid, OpponentStyle::Nation, rng);
            // Exact OpenFrontIO NationExecution.ts:116-129 attack cadence (structures run at 0, 1/3, 2/3 phase!)
            nbot.cadence = match sim.config.difficulty {
                Difficulty::Easy => rng.gen_range(65..=100),
                Difficulty::Medium => rng.gen_range(55..=70),
                Difficulty::Hard => rng.gen_range(45..=60),
                Difficulty::Impossible => rng.gen_range(30..=50),
            };
            nbot.offset = rng.gen_range(0..nbot.cadence.max(1));
            opponents.push(OpponentController::Scripted(nbot));
            nation_spawn_coords.push((pid, coord_tile));
        }

        for i in 0..extra_human_rivals {
            let pid = sim.add_player(format!("Friend_{}", i), PlayerType::Human, PlayerBuffs::default());
            let use_league = league_slot_prob > 0.0 && !league_nets.is_empty() && rng.gen_bool(league_slot_prob);
            if use_league {
                let net = league_nets[rng.gen_range(0..league_nets.len())].clone();
                opponents.push(OpponentController::LeaguePolicy {
                    player_id: pid,
                    net,
                    state: AgentRuntimeState::default(),
                    cadence: 6,
                    offset: rng.gen_range(0..6),
                });
            } else {
                let st = if is_punisher {
                    match i % 3 {
                        0 | 1 => OpponentStyle::ExpertPunisher,
                        _ => {
                            if rng.gen_bool(0.5) {
                                OpponentStyle::ExpertEcoBoomer
                            } else {
                                OpponentStyle::ExpertNukeControl
                            }
                        }
                    }
                } else if rng.gen_bool(0.30) {
                    OpponentStyle::GoodHuman
                } else {
                    experts[i % experts.len()]
                };
                opponents.push(OpponentController::Scripted(ScriptedBot::new(pid, st, rng)));
            }
        }

        for i in 0..crowded_bots {
            let pid = sim.add_player(format!("Bot_{}", i), PlayerType::Bot, PlayerBuffs::default());
            opponents.push(OpponentController::Scripted(ScriptedBot::new(
                pid,
                OpponentStyle::Bot,
                rng,
            )));
        }

        // Match real OpenFrontIO tick-4 spawn timing: ALL Nations & Bots spawn BEFORE humans pick!
        for (idx, &(pid, coord_opt)) in nation_spawn_coords.iter().enumerate() {
            let spawned = coord_opt.map_or(false, |t| sim.spawn_player_at(pid, t));
            if !spawned {
                sim.spawn_player_random(pid);
            }
            if let Some(OpponentController::Scripted(b)) = opponents.get_mut(idx) {
                b.spawned = true;
            }
        }
        for opp in opponents.iter_mut().skip(num_nations + extra_human_rivals) {
            if let OpponentController::Scripted(bot) = opp {
                bot.act(&mut sim);
            }
        }
        // Spawn humans (agent + human friends in random order, matching multiplayer spawn phase!)
        let agent_human_pos = rng.gen_range(0..=extra_human_rivals);
        for (hi, opp) in opponents[num_nations..num_nations + extra_human_rivals]
            .iter_mut()
            .enumerate()
        {
            if hi == agent_human_pos {
                spawn_agent(&mut sim, agent_id, start_net);
            }
            match opp {
                OpponentController::Scripted(bot) => bot.act(&mut sim),
                OpponentController::LeaguePolicy { player_id, .. } => {
                    spawn_agent(&mut sim, *player_id, start_net);
                }
            }
        }
        if !sim.players[agent_id as usize].has_spawned {
            spawn_agent(&mut sim, agent_id, start_net);
        }
        sim.end_spawn_phase();
        return (sim, agent_id, 1 + num_nations + extra_human_rivals, opponents, lobby_family);
    }

    let agent_spawn_rank = rng.gen_range(0..effective_humans.max(1));

    for i in 0..effective_humans.saturating_sub(1) {
        let use_league = league_slot_prob > 0.0 && !league_nets.is_empty() && rng.gen_bool(league_slot_prob);

        let mut buffs = PlayerBuffs::default();
        if ep_buff > 1.0 {
            let eff_b = if use_league {
                1.0 + (ep_buff - 1.0) * 0.25
            } else {
                ep_buff
            };
            buffs.troop_growth_mult = eff_b;
            buffs.gold_mult = eff_b;
            buffs.max_troops_mult = 1.0 + (eff_b - 1.0) * 0.45;
            buffs.attack_efficiency_mult = 1.0 + (eff_b - 1.0) * 0.25;
            buffs.starting_gold_bonus = ((eff_b - 1.0) * 100_000.0).max(0.0) as u64;
        }
        let pid = sim.add_player(format!("Opp_{}", i), PlayerType::Human, buffs);

        if use_league {
            let net = league_nets[rng.gen_range(0..league_nets.len())].clone();
            opponents.push(OpponentController::LeaguePolicy {
                player_id: pid,
                net,
                state: AgentRuntimeState::default(),
                cadence: 6,
                offset: rng.gen_range(0..6),
            });
        } else {
            let style = match curriculum_tier {
                0 => OpponentStyle::Nation,
                1 => OpponentStyle::GoodHuman,
                _ => match lobby_family {
                    LobbyFamily::GoodHuman => OpponentStyle::GoodHuman,
                    _ => experts[i % experts.len()],
                },
            };
            opponents.push(OpponentController::Scripted(ScriptedBot::new(pid, style, rng)));
        }
    }

    for i in 0..num_bots {
        let pid = sim.add_player(format!("Bot_{}", i), PlayerType::Bot, PlayerBuffs::default());
        opponents.push(OpponentController::Scripted(ScriptedBot::new(
            pid,
            OpponentStyle::Bot,
            rng,
        )));
    }

    for (idx, opp) in opponents.iter_mut().enumerate() {
        if idx == agent_spawn_rank {
            spawn_agent(&mut sim, agent_id, start_net);
        }
        match opp {
            OpponentController::Scripted(bot) => bot.act(&mut sim),
            OpponentController::LeaguePolicy { player_id, .. } => {
                spawn_agent(&mut sim, *player_id, start_net);
            }
        }
    }
    if !sim.players[agent_id as usize].has_spawned {
        spawn_agent(&mut sim, agent_id, start_net);
    }
    sim.end_spawn_phase();

    (sim, agent_id, effective_humans, opponents, lobby_family)
}

fn spawn_agent(sim: &mut GameSim, pid: PlayerId, start_net: Option<&StartLocationNet>) {
    let feats = extract_start_features_from_sim(sim, pid);
    let tile = if let Some(net) = start_net {
        net.pick_best_tile(&feats)
    } else {
        let sc = heuristic_score_candidates(&feats);
        sc.iter()
            .enumerate()
            .filter(|&(i, _)| feats.candidate_valid[i])
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| feats.candidate_tiles[i])
    };
    if let Some(t) = tile {
        if !sim.spawn_player_at(pid, t) {
            sim.spawn_player_random(pid);
        }
    } else {
        sim.spawn_player_random(pid);
    }
}

fn pack_obs_dict<'py>(py: Python<'py>, obs_list: &[StrategyObs]) -> PyResult<Bound<'py, PyDict>> {
    let n = obs_list.len();
    let mut g_flat = Vec::with_capacity(n * GLOBAL_DIM);
    let mut e_flat = Vec::with_capacity(n * MAX_ENTITIES * ENTITY_DIM);
    let mut ev_flat = Vec::with_capacity(n * MAX_ENTITIES);
    let mut m_flat = Vec::with_capacity(n * MAP_CH * MAP_GRID * MAP_GRID);
    let mut mil_m = Vec::with_capacity(n * NUM_MIL_ACTIONS);
    let mut rat_m = Vec::with_capacity(n * NUM_RATIO_ACTIONS);
    let mut eco_m = Vec::with_capacity(n * NUM_ECON_ACTIONS);
    let mut spc_m = Vec::with_capacity(n * NUM_SPECIAL_ACTIONS);
    let mut troops_v = Vec::with_capacity(n);
    let mut tn_boat_v = Vec::with_capacity(n);

    for o in obs_list {
        g_flat.extend_from_slice(&o.global);
        for row in &o.entities {
            e_flat.extend_from_slice(row);
        }
        ev_flat.extend_from_slice(&o.entity_valid);
        m_flat.extend_from_slice(&o.map_grid);
        mil_m.extend_from_slice(&o.mil_mask);
        rat_m.extend_from_slice(&o.ratio_mask);
        eco_m.extend_from_slice(&o.econ_mask);
        spc_m.extend_from_slice(&o.special_mask);
        troops_v.push(o.troops as f32);
        tn_boat_v.push(o.tn_needs_boat);
    }

    let d = PyDict::new(py);
    d.set_item("global", PyArray1::from_vec(py, g_flat).reshape([n, GLOBAL_DIM])?)?;
    d.set_item("entities", PyArray1::from_vec(py, e_flat).reshape([n, MAX_ENTITIES, ENTITY_DIM])?)?;
    d.set_item("entity_valid", PyArray1::from_vec(py, ev_flat).reshape([n, MAX_ENTITIES])?)?;
    d.set_item("map_grid", PyArray1::from_vec(py, m_flat).reshape([n, MAP_CH, MAP_GRID, MAP_GRID])?)?;
    d.set_item("mil_mask", PyArray1::from_vec(py, mil_m).reshape([n, NUM_MIL_ACTIONS])?)?;
    d.set_item("ratio_mask", PyArray1::from_vec(py, rat_m).reshape([n, NUM_RATIO_ACTIONS])?)?;
    d.set_item("econ_mask", PyArray1::from_vec(py, eco_m).reshape([n, NUM_ECON_ACTIONS])?)?;
    d.set_item("special_mask", PyArray1::from_vec(py, spc_m).reshape([n, NUM_SPECIAL_ACTIONS])?)?;
    d.set_item("troops", PyArray1::from_vec(py, troops_v))?;
    d.set_item("tn_needs_boat", PyArray1::from_vec(py, tn_boat_v))?;
    Ok(d)
}

#[pyclass]
pub struct VecFrontEnv {
    envs: Vec<SingleEnv>,
    map_pool: Vec<Arc<GameMap>>,
    ruleset: RulesetMode,
    curriculum_tier: u8,
    opponent_buff: f64,
    num_humans: usize,
    num_bots: usize,
    max_ticks: u32,
    gamma: f32,
    shaping_coef: f32,
    start_net: Option<StartLocationNet>,
    league_nets: Vec<Arc<StrategyNet>>,
    league_total_added: usize,
}

#[pymethods]
impl VecFrontEnv {
    #[new]
    #[pyo3(signature = (
        num_envs,
        map_dirs,
        variant = "map16x",
        max_dim = Some(144),
        include_proc = 4,
        ruleset = "frontwars",
        curriculum_tier = 2,
        opponent_buff = 1.0,
        num_humans = 6,
        num_bots = 8,
        decision_ticks = 5,
        max_ticks = 2200,
        gamma = 0.995,
        shaping_coef = 0.8,
        start_net_path = None,
        seed = 42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        map_dirs: Vec<String>,
        variant: &str,
        max_dim: Option<u32>,
        include_proc: usize,
        ruleset: &str,
        curriculum_tier: u8,
        opponent_buff: f64,
        num_humans: usize,
        num_bots: usize,
        decision_ticks: u32,
        max_ticks: u32,
        gamma: f32,
        shaping_coef: f32,
        start_net_path: Option<String>,
        seed: u64,
    ) -> PyResult<Self> {
        let rs = parse_ruleset_mode(ruleset);
        let map_pool = load_map_pool_scaled(&map_dirs, variant, max_dim, include_proc, true, seed)?;
        let start_net = match start_net_path {
            Some(p) => {
                if !Path::new(&p).exists() {
                    return Err(PyRuntimeError::new_err(format!("start_net_path does not exist: {}", p)));
                }
                Some(
                    StartLocationNet::load(Path::new(&p))
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
                )
            }
            None => None,
        };
        let envs: Vec<SingleEnv> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                SingleEnv::new(
                    &map_pool,
                    rs,
                    curriculum_tier,
                    opponent_buff,
                    num_humans,
                    num_bots,
                    decision_ticks,
                    max_ticks,
                    start_net.as_ref(),
                    &[],
                    seed.wrapping_add((i as u64 + 1) * 1_000_003),
                )
            })
            .collect();

        Ok(Self {
            envs,
            map_pool,
            ruleset: rs,
            curriculum_tier,
            opponent_buff,
            num_humans,
            num_bots,
            max_ticks,
            gamma,
            shaping_coef,
            start_net,
            league_nets: Vec::new(),
            league_total_added: 0,
        })
    }

    fn set_curriculum(&mut self, tier: u8, opponent_buff: f64) {
        self.curriculum_tier = tier;
        self.opponent_buff = opponent_buff;
    }

    /// Add a frozen League snapshot while preserving long-term style diversity:
    /// slots 0..4 hold pinned early/milestone checkpoints; slots 4..10 rotate recent elites!
    fn add_league_checkpoint(&mut self, weights_path: String) -> PyResult<()> {
        let net = Arc::new(
            StrategyNet::load(Path::new(&weights_path))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        );
        self.league_total_added += 1;
        const MAX_POOL: usize = 10;
        const PINNED_SLOTS: usize = 4;
        if self.league_nets.len() < MAX_POOL {
            self.league_nets.push(net);
        } else {
            // Rotate recent slots [PINNED_SLOTS..MAX_POOL) while keeping earliest milestones pinned!
            let recent_idx = PINNED_SLOTS + (self.league_total_added % (MAX_POOL - PINNED_SLOTS));
            self.league_nets[recent_idx] = net;
        }
        Ok(())
    }

    fn load_start_net(&mut self, weights_path: String) -> PyResult<()> {
        let net = StartLocationNet::load(Path::new(&weights_path))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        self.start_net = Some(net);
        Ok(())
    }

    /// Drain and return aggregated completed-episode telemetry (SAMs, Silos, H-Bombs, MIRVs, reserves, per-family WR).
    fn pop_episode_stats<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut agg = EpisodeTelemetry::default();
        for e in &mut self.envs {
            agg.merge(&e.telemetry);
            e.telemetry = EpisodeTelemetry::default();
        }
        let d = PyDict::new(py);
        d.set_item("episodes", agg.episodes)?;
        d.set_item("wins", agg.wins)?;
        d.set_item("conquest_wins", agg.conquest_wins)?;
        d.set_item("factories_built", agg.factories_built)?;
        d.set_item("sams_built", agg.sams_built)?;
        d.set_item("silos_built", agg.silos_built)?;
        d.set_item("atoms_fired", agg.atoms_fired)?;
        d.set_item("hydro_fired", agg.hydro_fired)?;
        d.set_item("mirv_fired", agg.mirv_fired)?;
        d.set_item("reserves_started", agg.reserves_started)?;
        d.set_item("reserves_completed", agg.reserves_completed)?;
        d.set_item("reserves_cancelled", agg.reserves_cancelled)?;
        d.set_item("gh_eps", agg.gh_eps)?;
        d.set_item("gh_wins", agg.gh_wins)?;
        d.set_item("exp_eps", agg.exp_eps)?;
        d.set_item("exp_wins", agg.exp_wins)?;
        d.set_item("buff_eps", agg.buff_eps)?;
        d.set_item("buff_wins", agg.buff_wins)?;
        d.set_item("league_eps", agg.league_eps)?;
        d.set_item("league_wins", agg.league_wins)?;
        d.set_item("crowded_eps", agg.crowded_eps)?;
        d.set_item("crowded_wins", agg.crowded_wins)?;
        d.set_item("friends_eps", agg.friends_eps)?;
        d.set_item("friends_wins", agg.friends_wins)?;
        d.set_item("punisher_eps", agg.punisher_eps)?;
        d.set_item("punisher_wins", agg.punisher_wins)?;
        Ok(d)
    }

    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let map_pool = &self.map_pool;
        let rs = self.ruleset;
        let tier = self.curriculum_tier;
        let buff = self.opponent_buff;
        let nh = self.num_humans;
        let nb = self.num_bots;
        let mt = self.max_ticks;
        let snet = self.start_net.as_ref();
        let lnets = &self.league_nets;

        let obs: Vec<StrategyObs> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .map(|e| {
                    e.reset(map_pool, rs, tier, buff, nh, nb, mt, snet, lnets);
                    e.last_obs.clone()
                })
                .collect()
        });
        pack_obs_dict(py, &obs)
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        mil: PyReadonlyArray1<'py, i64>,
        ratio: PyReadonlyArray1<'py, i64>,
        econ: PyReadonlyArray1<'py, i64>,
        special: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        let mil_s = mil.as_slice()?;
        let rat_s = ratio.as_slice()?;
        let eco_s = econ.as_slice()?;
        let spc_s = special.as_slice()?;

        let map_pool = &self.map_pool;
        let rs = self.ruleset;
        let tier = self.curriculum_tier;
        let buff = self.opponent_buff;
        let nh = self.num_humans;
        let nb = self.num_bots;
        let mt = self.max_ticks;
        let gamma = self.gamma;
        let shaping = self.shaping_coef;
        let snet = self.start_net.as_ref();
        let lnets = &self.league_nets;

        let results: Vec<(StrategyObs, f32, bool, bool, u16)> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(i, e)| {
                    e.step_decision(
                        mil_s[i] as usize,
                        rat_s[i] as usize,
                        eco_s[i] as usize,
                        spc_s[i] as usize,
                        gamma,
                        shaping,
                        map_pool,
                        rs,
                        tier,
                        buff,
                        nh,
                        nb,
                        mt,
                        snet,
                        lnets,
                    )
                })
                .collect()
        });

        let mut obs = Vec::with_capacity(results.len());
        let mut rews = Vec::with_capacity(results.len());
        let mut dones = Vec::with_capacity(results.len());
        let mut wons = Vec::with_capacity(results.len());
        let mut places = Vec::with_capacity(results.len());
        for (o, r, d, w, p) in results {
            obs.push(o);
            rews.push(r);
            dones.push(d);
            wons.push(w);
            places.push(p as i32);
        }

        let obs_dict = pack_obs_dict(py, &obs)?;
        Ok((
            obs_dict,
            PyArray1::from_vec(py, rews),
            PyArray1::from_vec(py, dones),
            PyArray1::from_vec(py, wons),
            PyArray1::from_vec(py, places),
        ))
    }

    /// Generate a fast batch of `(obs, teacher_actions)` using `grandmaster_teacher_decision`
    /// across all parallel environments for Behavioral Cloning warm-start!
    fn collect_teacher_steps<'py>(
        &mut self,
        py: Python<'py>,
        steps_per_env: usize,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        let map_pool = &self.map_pool;
        let rs = self.ruleset;
        let tier = self.curriculum_tier;
        let buff = self.opponent_buff;
        let nh = self.num_humans;
        let nb = self.num_bots;
        let mt = self.max_ticks;
        let gamma = self.gamma;
        let shaping = self.shaping_coef;
        let snet = self.start_net.as_ref();
        let lnets = &self.league_nets;

        let chunks: Vec<Vec<(StrategyObs, i64, i64, i64, i64)>> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .map(|e| {
                    let mut buf = Vec::with_capacity(steps_per_env);
                    for _ in 0..steps_per_env {
                        let o = e.last_obs.clone();
                        let dec = grandmaster_teacher_decision(&e.sim, e.agent_id, &o);
                        buf.push((
                            o,
                            dec.mil_action as i64,
                            dec.ratio_action as i64,
                            dec.econ_action as i64,
                            dec.special_action as i64,
                        ));
                        e.step_decision(
                            dec.mil_action,
                            dec.ratio_action,
                            dec.econ_action,
                            dec.special_action,
                            gamma,
                            shaping,
                            map_pool,
                            rs,
                            tier,
                            buff,
                            nh,
                            nb,
                            mt,
                            snet,
                            lnets,
                        );
                    }
                    buf
                })
                .collect()
        });

        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut all_obs = Vec::with_capacity(total);
        let mut mils = Vec::with_capacity(total);
        let mut rats = Vec::with_capacity(total);
        let mut ecos = Vec::with_capacity(total);
        let mut spcs = Vec::with_capacity(total);
        for c in chunks {
            for (o, m, r, ec, sp) in c {
                all_obs.push(o);
                mils.push(m);
                rats.push(r);
                ecos.push(ec);
                spcs.push(sp);
            }
        }
        let d = pack_obs_dict(py, &all_obs)?;
        Ok((
            d,
            PyArray1::from_vec(py, mils),
            PyArray1::from_vec(py, rats),
            PyArray1::from_vec(py, ecos),
            PyArray1::from_vec(py, spcs),
        ))
    }

    /// Collect focused opening & early-contact teacher steps (`tick - start_tick <= max_opening_ticks`)
    /// across all parallel environments (resetting each env as soon as it passes `max_opening_ticks`)
    /// for targeted Hybrid Opening + Replay Imitation warm-start!
    #[pyo3(signature = (steps_per_env, max_opening_ticks = 450))]
    fn collect_opening_teacher_steps<'py>(
        &mut self,
        py: Python<'py>,
        steps_per_env: usize,
        max_opening_ticks: u32,
    ) -> PyResult<(
        Bound<'py, PyDict>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        let map_pool = &self.map_pool;
        let rs = self.ruleset;
        let tier = self.curriculum_tier;
        let buff = self.opponent_buff;
        let nh = self.num_humans;
        let nb = self.num_bots;
        let mt = self.max_ticks;
        let gamma = self.gamma;
        let shaping = self.shaping_coef;
        let snet = self.start_net.as_ref();
        let lnets = &self.league_nets;

        let chunks: Vec<Vec<(StrategyObs, i64, i64, i64, i64)>> = py.allow_threads(|| {
            self.envs
                .par_iter_mut()
                .map(|e| {
                    let mut buf = Vec::with_capacity(steps_per_env);
                    e.reset(map_pool, rs, tier, buff, nh, nb, mt, snet, lnets);
                    for _ in 0..steps_per_env {
                        if e.sim.tick.saturating_sub(e.sim.start_tick) > max_opening_ticks {
                            e.reset(map_pool, rs, tier, buff, nh, nb, mt, snet, lnets);
                        }
                        let o = e.last_obs.clone();
                        let dec = grandmaster_teacher_decision(&e.sim, e.agent_id, &o);
                        buf.push((
                            o,
                            dec.mil_action as i64,
                            dec.ratio_action as i64,
                            dec.econ_action as i64,
                            dec.special_action as i64,
                        ));
                        e.step_decision(
                            dec.mil_action,
                            dec.ratio_action,
                            dec.econ_action,
                            dec.special_action,
                            gamma,
                            shaping,
                            map_pool,
                            rs,
                            tier,
                            buff,
                            nh,
                            nb,
                            mt,
                            snet,
                            lnets,
                        );
                    }
                    buf
                })
                .collect()
        });

        let total: usize = chunks.iter().map(|c| c.len()).sum();
        let mut all_obs = Vec::with_capacity(total);
        let mut mils = Vec::with_capacity(total);
        let mut rats = Vec::with_capacity(total);
        let mut ecos = Vec::with_capacity(total);
        let mut spcs = Vec::with_capacity(total);
        for c in chunks {
            for (o, m, r, ec, sp) in c {
                all_obs.push(o);
                mils.push(m);
                rats.push(r);
                ecos.push(ec);
                spcs.push(sp);
            }
        }
        let d = pack_obs_dict(py, &all_obs)?;
        Ok((
            d,
            PyArray1::from_vec(py, mils),
            PyArray1::from_vec(py, rats),
            PyArray1::from_vec(py, ecos),
            PyArray1::from_vec(py, spcs),
        ))
    }
}

/// Generate paired-seed counterfactual spawn-quality rollouts in parallel via Rayon!
#[pyfunction]
#[pyo3(signature = (
    map_dirs,
    num_scenarios,
    candidates_per_scenario = 6,
    rollout_ticks = 4500,
    variant = "map16x",
    max_dim = Some(128),
    include_proc = 4,
    ruleset = "frontwars",
    num_humans = 6,
    num_bots = 8,
    strategy_net_path = None,
    seed = 100
))]
#[allow(clippy::too_many_arguments)]
fn collect_start_dataset<'py>(
    py: Python<'py>,
    map_dirs: Vec<String>,
    num_scenarios: usize,
    candidates_per_scenario: usize,
    rollout_ticks: u32,
    variant: &str,
    max_dim: Option<u32>,
    include_proc: usize,
    ruleset: &str,
    num_humans: usize,
    num_bots: usize,
    strategy_net_path: Option<String>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let rs = parse_ruleset(ruleset);
    let map_pool = load_map_pool_scaled(&map_dirs, variant, max_dim, include_proc, true, seed)?;
    let strategy_net = match strategy_net_path {
        Some(p) => {
            if !Path::new(&p).exists() {
                return Err(PyRuntimeError::new_err(format!("strategy_net_path does not exist: {}", p)));
            }
            Some(Arc::new(
                StrategyNet::load(Path::new(&p))
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            ))
        }
        None => None,
    };

    struct ScenarioSample {
        map_grid: Vec<f32>,
        cells_x: Vec<i64>,
        cells_y: Vec<i64>,
        locals: Vec<f32>,
        valid: Vec<bool>,
        eval_mask: Vec<bool>,
        eval_scores: Vec<f32>,
    }

    let samples: Vec<ScenarioSample> = py.allow_threads(|| {
        (0..num_scenarios)
            .into_par_iter()
            .map(|sc_i| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add((sc_i as u64 + 1) * 999_983));
                let map = map_pool[rng.gen_range(0..map_pool.len())].clone();
                let ep_seed: u64 = rng.gen();
                let mut cfg = match rs {
                    Ruleset::FrontWars => SimConfig::frontwars_default(ep_seed),
                    Ruleset::OpenFront => SimConfig::openfront_default(ep_seed),
                };
                cfg.max_ticks = rollout_ticks;
                cfg.fast_spawn_phase = true;

                // Mix 55% realistic Crowded Nation+Bot(+Friends) lobbies (matching live server!) with 45% 2/4/6p Expert/GoodHuman lobbies!
                let crowded_lobby = rng.gen_bool(0.55);
                if crowded_lobby {
                    cfg.difficulty = match rng.gen_range(0..20) {
                        0..=2 => Difficulty::Easy,
                        3..=7 => Difficulty::Medium,
                        8..=14 => Difficulty::Hard,
                        _ => Difficulty::Impossible,
                    };
                }
                let eff_humans = if num_humans == 0 {
                    *[2usize, 4, 6].get(rng.gen_range(0..3)).unwrap()
                } else {
                    num_humans
                };
                let gh_lobby = rng.gen_bool(0.35);
                let mut base_sim = GameSim::new(map.clone(), cfg.clone());
                let agent_id = base_sim.add_player("FrontAI", PlayerType::Human, PlayerBuffs::default());
                let experts = OpponentStyle::expert_archetypes();
                let mut opp_specs: Vec<(PlayerId, PlayerType, OpponentStyle, f64)> = Vec::new();
                if crowded_lobby {
                    let manifest_n = map.nations.len();
                    let num_nations = if manifest_n > 0 {
                        if rng.gen_bool(0.75) {
                            manifest_n.min(76)
                        } else {
                            let lo = (manifest_n / 4).clamp(10, 22);
                            let hi = (manifest_n / 2).clamp(lo, 36);
                            rng.gen_range(lo..=hi)
                        }
                    } else {
                        rng.gen_range(16..=30)
                    };
                    for i in 0..num_nations {
                        let strength = map.nations.get(i).map(|n| n.strength).unwrap_or(1.0);
                        let pid = base_sim.add_player(format!("N_{}", i), PlayerType::Nation, PlayerBuffs::default());
                        base_sim.players[pid as usize].nation_strength = strength;
                        opp_specs.push((pid, PlayerType::Nation, OpponentStyle::Nation, strength));
                    }
                    let friend_cnt = if rng.gen_bool(0.45) { rng.gen_range(1..=4) } else { 0 };
                    for i in 0..friend_cnt {
                        let pid = base_sim.add_player(format!("F_{}", i), PlayerType::Human, PlayerBuffs::default());
                        let st = if rng.gen_bool(0.35) { OpponentStyle::GoodHuman } else { experts[rng.gen_range(0..experts.len())] };
                        opp_specs.push((pid, PlayerType::Human, st, 1.0));
                    }
                    let c_bots = rng.gen_range(16..=26);
                    for i in 0..c_bots {
                        let pid = base_sim.add_player(format!("B_{}", i), PlayerType::Bot, PlayerBuffs::default());
                        opp_specs.push((pid, PlayerType::Bot, OpponentStyle::Bot, 1.0));
                    }
                } else {
                    for i in 0..eff_humans.saturating_sub(1) {
                        let pid = base_sim.add_player(format!("E_{}", i), PlayerType::Human, PlayerBuffs::default());
                        let st = if gh_lobby {
                            OpponentStyle::GoodHuman
                        } else {
                            experts[rng.gen_range(0..experts.len())]
                        };
                        opp_specs.push((pid, PlayerType::Human, st, 1.0));
                    }
                    for i in 0..num_bots {
                        let pid = base_sim.add_player(format!("B_{}", i), PlayerType::Bot, PlayerBuffs::default());
                        opp_specs.push((pid, PlayerType::Bot, OpponentStyle::Bot, 1.0));
                    }
                }

                // In crowded lobbies, ALL Nations & Bots spawn BEFORE humans pick (matching tick-4 live engine!)
                let mut pre_bots: Vec<ScriptedBot> = opp_specs
                    .iter()
                    .map(|&(pid, _, st, _)| {
                        let mut b = ScriptedBot::new(pid, st, &mut rng);
                        if st == OpponentStyle::Nation {
                            b.cadence = match cfg.difficulty {
                                Difficulty::Easy => rng.gen_range(65..=100),
                                Difficulty::Medium => rng.gen_range(55..=70),
                                Difficulty::Hard => rng.gen_range(45..=60),
                                Difficulty::Impossible => rng.gen_range(30..=50),
                            };
                            b.offset = rng.gen_range(0..b.cadence.max(1));
                        }
                        b
                    })
                    .collect();
                if crowded_lobby {
                    let mut n_idx = 0usize;
                    for (i, b) in pre_bots.iter_mut().enumerate() {
                        let ptype = opp_specs[i].1;
                        if ptype == PlayerType::Nation {
                            if n_idx < map.nations.len() {
                                let mn = &map.nations[n_idx];
                                let t = map.tile_ref(mn.x.min(map.width - 1), mn.y.min(map.height - 1));
                                n_idx += 1;
                                if base_sim.spawn_player_at(b.player_id, t) {
                                    b.spawned = true;
                                    continue;
                                }
                            }
                            n_idx += 1;
                            b.act(&mut base_sim);
                        } else if ptype == PlayerType::Bot || rng.gen_bool(0.5) {
                            b.act(&mut base_sim);
                        }
                    }
                } else {
                    let pre_spawn_count = rng.gen_range(0..=opp_specs.len().min(eff_humans));
                    for b in pre_bots.iter_mut().take(pre_spawn_count) {
                        b.act(&mut base_sim);
                    }
                }

                let feats = extract_start_features_from_sim(&base_sim, agent_id);
                let valid_indices: Vec<usize> = (0..START_CANDIDATES)
                    .filter(|&i| feats.candidate_valid[i])
                    .collect();

                let mut chosen_cands: Vec<usize> = Vec::new();
                if !valid_indices.is_empty() {
                    let heur = heuristic_score_candidates(&feats);
                    let mut ranked = valid_indices.clone();
                    ranked.sort_by(|&a, &b| heur[b].total_cmp(&heur[a]));
                    for &c in ranked.iter().take(3.min(candidates_per_scenario)) {
                        chosen_cands.push(c);
                    }
                    while chosen_cands.len() < candidates_per_scenario.min(valid_indices.len()) {
                        let pick = valid_indices[rng.gen_range(0..valid_indices.len())];
                        if !chosen_cands.contains(&pick) {
                            chosen_cands.push(pick);
                        }
                    }
                }

                let mut eval_mask = vec![false; START_CANDIDATES];
                let mut eval_scores = vec![0.0f32; START_CANDIDATES];
                let mut raw_vals: Vec<(usize, f32)> = Vec::new();

                let base_spawns: Vec<(PlayerId, Option<u32>)> = base_sim
                    .players
                    .iter()
                    .skip(1)
                    .map(|p| (p.id, p.spawn_tile))
                    .collect();

                for &cand_idx in &chosen_cands {
                    let mut sim = GameSim::new(map.clone(), cfg.clone());
                    let aid = sim.add_player("FrontAI", PlayerType::Human, PlayerBuffs::default());
                    let mut bots = Vec::new();
                    let mut roll_rng = ChaCha8Rng::seed_from_u64(ep_seed.wrapping_add(777));
                    for &(pid_orig, ptype, st, strength) in &opp_specs {
                        let pid = sim.add_player(format!("O_{}", pid_orig), ptype, PlayerBuffs::default());
                        sim.players[pid as usize].nation_strength = strength;
                        let mut b = ScriptedBot::new(pid, st, &mut roll_rng);
                        if st == OpponentStyle::Nation {
                            b.cadence = match cfg.difficulty {
                                Difficulty::Easy => roll_rng.gen_range(65..=100),
                                Difficulty::Medium => roll_rng.gen_range(55..=70),
                                Difficulty::Hard => roll_rng.gen_range(45..=60),
                                Difficulty::Impossible => roll_rng.gen_range(30..=50),
                            };
                            b.offset = roll_rng.gen_range(0..b.cadence.max(1));
                        }
                        bots.push(b);
                    }
                    for &(pid_orig, sp_opt) in &base_spawns {
                        if pid_orig != aid {
                            if let Some(t) = sp_opt {
                                sim.spawn_player_at(pid_orig, t);
                                if let Some(b) = bots.iter_mut().find(|b| b.player_id == pid_orig) {
                                    b.spawned = true;
                                }
                            }
                        }
                    }
                    let ctile = feats.candidate_tiles[cand_idx];
                    if !sim.spawn_player_at(aid, ctile) {
                        continue;
                    }
                    for b in &mut bots {
                        if !b.spawned {
                            b.act(&mut sim);
                        }
                    }
                    sim.end_spawn_phase();

                    let mut a_state = AgentRuntimeState::default();
                    while !sim.done && sim.players[aid as usize].alive && sim.tick < rollout_ticks {
                        if sim.tick % 4 == 0 {
                            let o = extract_strategy_obs_with_state(&sim, aid, &mut a_state);
                            let dec = if let Some(ref snet) = strategy_net {
                                snet.select_with_config(&o, SamplingConfig::alphastar(), &mut roll_rng)
                            } else {
                                grandmaster_teacher_decision(&sim, aid, &o)
                            };
                            execute_strategy_decision_with_state(&mut sim, aid, &o, dec, &mut a_state);
                        }
                        for b in &mut bots {
                            b.act(&mut sim);
                        }
                        sim.step_tick();
                    }

                    let p = &sim.players[aid as usize];
                    let non_f = sim.non_fallout_land().max(1) as f32;
                    let share = (p.num_tiles_owned as f32) / non_f;
                    let win_b = if sim.winner == Some(aid) {
                        if sim.won_by_threshold { 5.5 } else { 3.5 }
                    } else {
                        0.0
                    };
                    let alive_b = if p.alive {
                        1.2
                    } else {
                        -2.2 * (1.0 - (sim.tick as f32 / rollout_ticks.max(1) as f32))
                    };
                    let econ_b = ((p.total_gold_earned as f32 + 1.0).ln() / 16.0).min(1.2);
                    let troop_b = ((p.troops as f32 + 1.0).ln() / 15.0).min(1.0);
                    let kill_b = (p.players_conquered as f32) * 0.40;
                    let score = win_b + alive_b + share * 6.5 + econ_b + troop_b * 0.5 + kill_b;
                    raw_vals.push((cand_idx, score));
                }

                if !raw_vals.is_empty() {
                    let mean: f32 =
                        raw_vals.iter().map(|x| x.1).sum::<f32>() / (raw_vals.len() as f32);
                    let var: f32 = raw_vals
                        .iter()
                        .map(|x| (x.1 - mean).powi(2))
                        .sum::<f32>()
                        / (raw_vals.len() as f32);
                    let std = var.sqrt().max(0.35);
                    for (ci, val) in raw_vals {
                        eval_mask[ci] = true;
                        eval_scores[ci] = ((val - mean) / std).clamp(-3.0, 3.0);
                    }
                }

                let cells_x: Vec<i64> = feats.candidate_cells.iter().map(|&(x, _)| x as i64).collect();
                let cells_y: Vec<i64> = feats.candidate_cells.iter().map(|&(_, y)| y as i64).collect();
                ScenarioSample {
                    map_grid: feats.map_grid,
                    cells_x,
                    cells_y,
                    locals: feats.candidate_local,
                    valid: feats.candidate_valid,
                    eval_mask,
                    eval_scores,
                }
            })
            .collect()
    });

    let n = samples.len();
    let mut maps_flat = Vec::with_capacity(n * START_MAP_CH * START_GRID * START_GRID);
    let mut cx_flat = Vec::with_capacity(n * START_CANDIDATES);
    let mut cy_flat = Vec::with_capacity(n * START_CANDIDATES);
    let mut loc_flat = Vec::with_capacity(n * START_CANDIDATES * START_LOCAL_DIM);
    let mut val_flat = Vec::with_capacity(n * START_CANDIDATES);
    let mut em_flat = Vec::with_capacity(n * START_CANDIDATES);
    let mut es_flat = Vec::with_capacity(n * START_CANDIDATES);

    for s in samples {
        maps_flat.extend_from_slice(&s.map_grid);
        cx_flat.extend_from_slice(&s.cells_x);
        cy_flat.extend_from_slice(&s.cells_y);
        loc_flat.extend_from_slice(&s.locals);
        val_flat.extend_from_slice(&s.valid);
        em_flat.extend_from_slice(&s.eval_mask);
        es_flat.extend_from_slice(&s.eval_scores);
    }

    let d = PyDict::new(py);
    d.set_item("map_grid", PyArray1::from_vec(py, maps_flat).reshape([n, START_MAP_CH, START_GRID, START_GRID])?)?;
    d.set_item("cells_x", PyArray1::from_vec(py, cx_flat).reshape([n, START_CANDIDATES])?)?;
    d.set_item("cells_y", PyArray1::from_vec(py, cy_flat).reshape([n, START_CANDIDATES])?)?;
    d.set_item("locals", PyArray1::from_vec(py, loc_flat).reshape([n, START_CANDIDATES, START_LOCAL_DIM])?)?;
    d.set_item("valid", PyArray1::from_vec(py, val_flat).reshape([n, START_CANDIDATES])?)?;
    d.set_item("eval_mask", PyArray1::from_vec(py, em_flat).reshape([n, START_CANDIDATES])?)?;
    d.set_item("eval_scores", PyArray1::from_vec(py, es_flat).reshape([n, START_CANDIDATES])?)?;
    Ok(d)
}

/// Fast balanced parallel evaluation of pure-Rust `FrontAiAgent` with early-stop on agent death
/// and full Factory/SAM/Silo/Nuke & reserve telemetry!
#[pyfunction]
#[pyo3(signature = (
    map_dirs,
    num_games = 40,
    variant = "map16x",
    max_dim = Some(160),
    ruleset = "frontwars",
    opponent_tier = 2,
    opponent_buff = 1.0,
    num_humans = 6,
    num_bots = 8,
    max_ticks = 3000,
    decision_ticks = 4,
    start_net_path = None,
    strategy_net_path = None,
    seed = 9001
))]
#[allow(clippy::too_many_arguments)]
fn evaluate_rust_agent<'py>(
    py: Python<'py>,
    map_dirs: Vec<String>,
    num_games: usize,
    variant: &str,
    max_dim: Option<u32>,
    ruleset: &str,
    opponent_tier: u8,
    opponent_buff: f64,
    num_humans: usize,
    num_bots: usize,
    max_ticks: u32,
    decision_ticks: u32,
    start_net_path: Option<String>,
    strategy_net_path: Option<String>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let rs = parse_ruleset_mode(ruleset);
    let map_pool = load_map_pool_scaled(&map_dirs, variant, max_dim, 0, true, seed)?;
    if let Some(ref p) = start_net_path {
        if !Path::new(p).exists() {
            return Err(PyRuntimeError::new_err(format!("start_net_path does not exist: {}", p)));
        }
    }
    if let Some(ref p) = strategy_net_path {
        if !Path::new(p).exists() {
            return Err(PyRuntimeError::new_err(format!("strategy_net_path does not exist: {}", p)));
        }
    }
    let s_path = start_net_path.map(PathBuf::from);
    let p_path = strategy_net_path.map(PathBuf::from);
    let mut agent = FrontAiAgent::load(s_path.as_deref(), p_path.as_deref())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    agent.decision_interval = decision_ticks.max(1);

    struct EvalRow {
        won: bool,
        conquest: bool,
        place: u16,
        game_ticks: u32,
        agent_ticks: u32,
        share: f64,
        state: AgentRuntimeState,
    }

    let results: Vec<EvalRow> = py.allow_threads(|| {
        (0..num_games)
            .into_par_iter()
            .map(|gi| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add((gi as u64 + 1) * 65537));
                // Balanced per-map cycling so every map in `map_dirs` receives equal game count!
                let (mut sim, agent_id, eff_humans, mut opponents, _) = build_episode(
                    &map_pool,
                    Some(gi),
                    rs,
                    opponent_tier,
                    opponent_buff,
                    false,
                    num_humans,
                    num_bots,
                    max_ticks,
                    agent.start_net.as_ref(),
                    &[],
                    &mut rng,
                );
                let mut a_state = AgentRuntimeState::default();
                let mut agent_alive_tick = 0u32;
                // Stop immediately once Oscar dies — zero wasted bot-vs-bot post-mortem ticks!
                let mut act_rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add((gi as u64 + 1) * 131_071));
                while !sim.done && sim.players[agent_id as usize].alive {
                    agent_alive_tick = sim.tick;
                    if sim.tick % agent.decision_interval == 0 {
                        let (obs, dec) = agent.decide_with_sampling(
                            &sim,
                            agent_id,
                            &mut a_state,
                            SamplingConfig::alphastar(),
                            &mut act_rng,
                        );
                        execute_strategy_decision_with_state(&mut sim, agent_id, &obs, dec, &mut a_state);
                    }
                    for opp in &mut opponents {
                        if let OpponentController::Scripted(bot) = opp {
                            bot.act(&mut sim);
                        }
                    }
                    sim.step_tick();
                }
                if sim.players[agent_id as usize].alive {
                    agent_alive_tick = sim.tick;
                }
                let won = sim.winner == Some(agent_id);
                let conquest = won && sim.won_by_threshold;
                let place = sim.players[agent_id as usize]
                    .finish_place
                    .unwrap_or(eff_humans as u16);
                let share = (sim.players[agent_id as usize].num_tiles_owned as f64)
                    / (sim.non_fallout_land().max(1) as f64);
                EvalRow {
                    won,
                    conquest,
                    place,
                    game_ticks: sim.tick,
                    agent_ticks: agent_alive_tick,
                    share,
                    state: a_state,
                }
            })
            .collect()
    });

    let n = results.len().max(1) as f64;
    let wins = results.iter().filter(|r| r.won).count();
    let conquest_wins = results.iter().filter(|r| r.conquest).count();
    let avg_place = results.iter().map(|r| r.place as f64).sum::<f64>() / n;
    let avg_ticks = results.iter().map(|r| r.game_ticks as f64).sum::<f64>() / n;
    let avg_agent_ticks = results.iter().map(|r| r.agent_ticks as f64).sum::<f64>() / n;
    let avg_share = results.iter().map(|r| r.share).sum::<f64>() / n;
    let avg_factories = results.iter().map(|r| r.state.factories_built as f64).sum::<f64>() / n;
    let avg_sams = results.iter().map(|r| r.state.sams_built as f64).sum::<f64>() / n;
    let avg_silos = results.iter().map(|r| r.state.silos_built as f64).sum::<f64>() / n;
    let avg_atoms = results.iter().map(|r| r.state.atoms_fired as f64).sum::<f64>() / n;
    let avg_hydro = results.iter().map(|r| r.state.hydro_fired as f64).sum::<f64>() / n;
    let avg_mirv = results.iter().map(|r| r.state.mirv_fired as f64).sum::<f64>() / n;
    let avg_res_started = results.iter().map(|r| r.state.reserves_started as f64).sum::<f64>() / n;
    let avg_res_done = results.iter().map(|r| r.state.reserves_completed as f64).sum::<f64>() / n;

    let p_hat = (wins as f64) / n;
    let z = 1.96f64;
    let denom = 1.0 + z * z / n;
    let center = (p_hat + z * z / (2.0 * n)) / denom;
    let margin = (z * ((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n).sqrt()) / denom;

    let d = PyDict::new(py);
    d.set_item("games", results.len())?;
    d.set_item("wins", wins)?;
    d.set_item("conquest_wins", conquest_wins)?;
    d.set_item("win_rate", p_hat)?;
    d.set_item("wilson_lo95", (center - margin).max(0.0))?;
    d.set_item("wilson_hi95", (center + margin).min(1.0))?;
    d.set_item("avg_place", avg_place)?;
    d.set_item("avg_ticks", avg_ticks)?;
    d.set_item("avg_agent_ticks", avg_agent_ticks)?;
    d.set_item("avg_land_share", avg_share)?;
    d.set_item("avg_factories", avg_factories)?;
    d.set_item("avg_sams", avg_sams)?;
    d.set_item("avg_silos", avg_silos)?;
    d.set_item("avg_atoms", avg_atoms)?;
    d.set_item("avg_hydro", avg_hydro)?;
    d.set_item("avg_mirv", avg_mirv)?;
    d.set_item("avg_res_started", avg_res_started)?;
    d.set_item("avg_res_completed", avg_res_done)?;
    Ok(d)
}

struct EvalGame {
    sim: GameSim,
    agent_id: PlayerId,
    eff_humans: usize,
    opponents: Vec<OpponentController>,
    state: AgentRuntimeState,
    last_obs: StrategyObs,
    active: bool,
    alive_tick: u32,
    decision_ticks: u32,
}

/// Persistent GPU-batched evaluation harness: loads maps & StartLocationNet ONCE and runs
/// fixed-seed evaluation suites vectorized with early-stop on death so Python evaluates 15M/80M
/// models on GPU in `bfloat16` ~30-60x faster than single-step CPU Rust eval!
#[pyclass]
pub struct EvalVecEnv {
    map_pool: Vec<Arc<GameMap>>,
    ruleset: RulesetMode,
    start_net: Option<StartLocationNet>,
    games: Vec<EvalGame>,
    active_indices: Vec<usize>,
}

#[pymethods]
impl EvalVecEnv {
    #[new]
    #[pyo3(signature = (
        map_dirs,
        variant = "map16x",
        max_dim = Some(140),
        ruleset = "frontwars",
        start_net_path = None,
        seed = 9001
    ))]
    fn new(
        map_dirs: Vec<String>,
        variant: &str,
        max_dim: Option<u32>,
        ruleset: &str,
        start_net_path: Option<String>,
        seed: u64,
    ) -> PyResult<Self> {
        let rs = parse_ruleset_mode(ruleset);
        let map_pool = load_map_pool_scaled(&map_dirs, variant, max_dim, 0, true, seed)?;
        let start_net = match start_net_path {
            Some(p) => {
                if !Path::new(&p).exists() {
                    return Err(PyRuntimeError::new_err(format!("start_net_path does not exist: {}", p)));
                }
                Some(
                    StartLocationNet::load(Path::new(&p))
                        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
                )
            }
            None => None,
        };
        Ok(Self {
            map_pool,
            ruleset: rs,
            start_net,
            games: Vec::new(),
            active_indices: Vec::new(),
        })
    }

    #[pyo3(signature = (
        num_games = 24,
        opponent_tier = 2,
        opponent_buff = 1.0,
        num_humans = 6,
        num_bots = 8,
        max_ticks = 3000,
        decision_ticks = 4,
        seed = 9001
    ))]
    #[allow(clippy::too_many_arguments)]
    fn start_suite<'py>(
        &mut self,
        py: Python<'py>,
        num_games: usize,
        opponent_tier: u8,
        opponent_buff: f64,
        num_humans: usize,
        num_bots: usize,
        max_ticks: u32,
        decision_ticks: u32,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyDict>, usize)> {
        let map_pool = &self.map_pool;
        let rs = self.ruleset;
        let snet = self.start_net.as_ref();
        let dt = decision_ticks.max(1);

        let games: Vec<EvalGame> = py.allow_threads(|| {
            (0..num_games)
                .into_par_iter()
                .map(|gi| {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add((gi as u64 + 1) * 65537));
                    let (sim, agent_id, eff_humans, opponents, _) = build_episode(
                        map_pool,
                        Some(gi),
                        rs,
                        opponent_tier,
                        opponent_buff,
                        false,
                        num_humans,
                        num_bots,
                        max_ticks,
                        snet,
                        &[],
                        &mut rng,
                    );
                    let mut state = AgentRuntimeState::default();
                    let last_obs = extract_strategy_obs_with_state(&sim, agent_id, &mut state);
                    let active = !sim.done && sim.players[agent_id as usize].alive;
                    let alive_tick = sim.tick;
                    EvalGame {
                        sim,
                        agent_id,
                        eff_humans,
                        opponents,
                        state,
                        last_obs,
                        active,
                        alive_tick,
                        decision_ticks: dt,
                    }
                })
                .collect()
        });

        self.games = games;
        self.active_indices = self
            .games
            .iter()
            .enumerate()
            .filter_map(|(i, g)| if g.active { Some(i) } else { None })
            .collect();
        let active_obs: Vec<StrategyObs> = self
            .active_indices
            .iter()
            .map(|&i| self.games[i].last_obs.clone())
            .collect();
        let n_act = active_obs.len();
        let d = pack_obs_dict(py, &active_obs)?;
        Ok((d, n_act))
    }

    fn step_suite<'py>(
        &mut self,
        py: Python<'py>,
        mil: PyReadonlyArray1<'py, i64>,
        ratio: PyReadonlyArray1<'py, i64>,
        econ: PyReadonlyArray1<'py, i64>,
        special: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(Bound<'py, PyDict>, usize)> {
        let mil_s = mil.as_slice()?;
        let rat_s = ratio.as_slice()?;
        let eco_s = econ.as_slice()?;
        let spc_s = special.as_slice()?;
        if mil_s.len() != self.active_indices.len() {
            return Err(PyRuntimeError::new_err(format!(
                "step_suite action len {} != active count {}",
                mil_s.len(),
                self.active_indices.len()
            )));
        }

        // Map game_idx -> position in action slices for lock-free rayon parallel stepping!
        let mut act_pos = vec![usize::MAX; self.games.len()];
        for (pos, &gi) in self.active_indices.iter().enumerate() {
            act_pos[gi] = pos;
        }

        let games = &mut self.games;
        py.allow_threads(|| {
            games.par_iter_mut().enumerate().for_each(|(gi, g)| {
                let pos = act_pos[gi];
                if pos == usize::MAX || !g.active {
                    return;
                }
                let dec = StrategyDecision {
                    mil_action: mil_s[pos] as usize,
                    ratio_action: rat_s[pos] as usize,
                    econ_action: eco_s[pos] as usize,
                    special_action: spc_s[pos] as usize,
                    value: 0.0,
                };
                execute_strategy_decision_with_state(
                    &mut g.sim,
                    g.agent_id,
                    &g.last_obs,
                    dec,
                    &mut g.state,
                );
                for _ in 0..g.decision_ticks {
                    if g.sim.done || !g.sim.players[g.agent_id as usize].alive {
                        break;
                    }
                    g.alive_tick = g.sim.tick;
                    for opp in &mut g.opponents {
                        if let OpponentController::Scripted(bot) = opp {
                            bot.act(&mut g.sim);
                        }
                    }
                    g.sim.step_tick();
                }
                if g.sim.players[g.agent_id as usize].alive {
                    g.alive_tick = g.sim.tick;
                }
                if g.sim.done || !g.sim.players[g.agent_id as usize].alive {
                    g.active = false;
                } else {
                    g.last_obs = extract_strategy_obs_with_state(&g.sim, g.agent_id, &mut g.state);
                }
            });
        });

        self.active_indices = self
            .games
            .iter()
            .enumerate()
            .filter_map(|(i, g)| if g.active { Some(i) } else { None })
            .collect();
        let active_obs: Vec<StrategyObs> = self
            .active_indices
            .iter()
            .map(|&i| self.games[i].last_obs.clone())
            .collect();
        let n_act = active_obs.len();
        let d = pack_obs_dict(py, &active_obs)?;
        Ok((d, n_act))
    }

    fn get_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n_games = self.games.len();
        let n = n_games.max(1) as f64;
        let mut wins = 0usize;
        let mut conquest_wins = 0usize;
        let mut sum_place = 0.0f64;
        let mut sum_ticks = 0.0f64;
        let mut sum_agent_ticks = 0.0f64;
        let mut sum_share = 0.0f64;
        let mut sum_fac = 0.0f64;
        let mut sum_sams = 0.0f64;
        let mut sum_silos = 0.0f64;
        let mut sum_atoms = 0.0f64;
        let mut sum_hydro = 0.0f64;
        let mut sum_mirv = 0.0f64;
        let mut sum_res_s = 0.0f64;
        let mut sum_res_c = 0.0f64;

        for g in &self.games {
            let won = g.sim.winner == Some(g.agent_id);
            let conquest = won && g.sim.won_by_threshold;
            if won {
                wins += 1;
            }
            if conquest {
                conquest_wins += 1;
            }
            let place = g.sim.players[g.agent_id as usize]
                .finish_place
                .unwrap_or_else(|| {
                    if won {
                        1
                    } else {
                        let my_t = g.sim.players[g.agent_id as usize].num_tiles_owned;
                        let better = g
                            .sim
                            .players
                            .iter()
                            .skip(1)
                            .filter(|q| q.alive && q.player_type != PlayerType::Bot && q.num_tiles_owned > my_t)
                            .count();
                        (better + 1).min(g.eff_humans) as u16
                    }
                });
            let share = (g.sim.players[g.agent_id as usize].num_tiles_owned as f64)
                / (g.sim.non_fallout_land().max(1) as f64);
            sum_place += place as f64;
            sum_ticks += g.sim.tick as f64;
            sum_agent_ticks += g.alive_tick as f64;
            sum_share += share;
            sum_fac += g.state.factories_built as f64;
            sum_sams += g.state.sams_built as f64;
            sum_silos += g.state.silos_built as f64;
            sum_atoms += g.state.atoms_fired as f64;
            sum_hydro += g.state.hydro_fired as f64;
            sum_mirv += g.state.mirv_fired as f64;
            sum_res_s += g.state.reserves_started as f64;
            sum_res_c += g.state.reserves_completed as f64;
        }

        let p_hat = (wins as f64) / n;
        let z = 1.96f64;
        let denom = 1.0 + z * z / n;
        let center = (p_hat + z * z / (2.0 * n)) / denom;
        let margin = (z * ((p_hat * (1.0 - p_hat) + z * z / (4.0 * n)) / n).sqrt()) / denom;

        let d = PyDict::new(py);
        d.set_item("games", n_games)?;
        d.set_item("wins", wins)?;
        d.set_item("conquest_wins", conquest_wins)?;
        d.set_item("win_rate", p_hat)?;
        d.set_item("wilson_lo95", (center - margin).max(0.0))?;
        d.set_item("wilson_hi95", (center + margin).min(1.0))?;
        d.set_item("avg_place", sum_place / n)?;
        d.set_item("avg_ticks", sum_ticks / n)?;
        d.set_item("avg_agent_ticks", sum_agent_ticks / n)?;
        d.set_item("avg_land_share", sum_share / n)?;
        d.set_item("avg_factories", sum_fac / n)?;
        d.set_item("avg_sams", sum_sams / n)?;
        d.set_item("avg_silos", sum_silos / n)?;
        d.set_item("avg_atoms", sum_atoms / n)?;
        d.set_item("avg_hydro", sum_hydro / n)?;
        d.set_item("avg_mirv", sum_mirv / n)?;
        d.set_item("avg_res_started", sum_res_s / n)?;
        d.set_item("avg_res_completed", sum_res_c / n)?;
        Ok(d)
    }
}

/// Pure-Rust forward pass check for StrategyNet (for PyTorch <-> Rust equivalence testing!)
#[pyfunction]
fn rust_forward_strategy<'py>(
    py: Python<'py>,
    weights_path: String,
    global: PyReadonlyArray1<'py, f32>,
    entities: PyReadonlyArray2<'py, f32>,
    entity_valid: PyReadonlyArray1<'py, bool>,
    map_grid: PyReadonlyArray3<'py, f32>,
) -> PyResult<Bound<'py, PyDict>> {
    let net = StrategyNet::load(Path::new(&weights_path))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let mut g = [0.0f32; GLOBAL_DIM];
    g.copy_from_slice(global.as_slice()?);
    let mut e = [[0.0f32; ENTITY_DIM]; MAX_ENTITIES];
    let e_flat = entities.as_slice()?;
    for i in 0..MAX_ENTITIES {
        e[i].copy_from_slice(&e_flat[i * ENTITY_DIM..(i + 1) * ENTITY_DIM]);
    }
    let mut ev = [false; MAX_ENTITIES];
    ev.copy_from_slice(entity_valid.as_slice()?);
    let mg = map_grid.as_slice()?.to_vec();

    let mut mil_mask = [true; NUM_MIL_ACTIONS];
    let mut special_mask = [true; NUM_SPECIAL_ACTIONS];
    for k in 0..MAX_ENTITIES {
        if !ev[k] {
            mil_mask[2 + k] = false;
            mil_mask[2 + MAX_ENTITIES + k] = false;
            mil_mask[2 + MAX_ENTITIES * 2 + k] = false;
            special_mask[1 + k] = false;
            special_mask[1 + MAX_ENTITIES + k] = false;
            special_mask[1 + MAX_ENTITIES * 2 + k] = false;
            special_mask[1 + MAX_ENTITIES * 3 + k] = false;
            special_mask[1 + MAX_ENTITIES * 4 + k] = false;
        }
    }
    let obs = StrategyObs {
        global: g,
        entities: e,
        entity_ids: [0; MAX_ENTITIES],
        entity_valid: ev,
        map_grid: mg,
        mil_mask,
        ratio_mask: [true; NUM_RATIO_ACTIONS],
        econ_mask: [true; NUM_ECON_ACTIONS],
        special_mask,
        troops: 100_000.0,
        tn_needs_boat: false,
    };
    let out = net.forward(&obs);
    let greedy = net.select_greedy(&obs);
    let d = PyDict::new(py);
    d.set_item("mil_logits", PyArray1::from_vec(py, out.mil_logits))?;
    d.set_item("ratio_logits", PyArray1::from_vec(py, out.ratio_logits))?;
    d.set_item("econ_logits", PyArray1::from_vec(py, out.econ_logits))?;
    d.set_item("special_logits", PyArray1::from_vec(py, out.special_logits))?;
    d.set_item("value", out.value)?;
    d.set_item("greedy_mil", greedy.mil_action)?;
    d.set_item("greedy_ratio", greedy.ratio_action)?;
    d.set_item("greedy_econ", greedy.econ_action)?;
    d.set_item("greedy_special", greedy.special_action)?;
    Ok(d)
}

/// Pure-Rust forward pass check for StartLocationNet (for PyTorch <-> Rust equivalence testing!)
#[pyfunction]
fn rust_forward_start<'py>(
    py: Python<'py>,
    weights_path: String,
    map_grid: PyReadonlyArray3<'py, f32>,
    cells_x: PyReadonlyArray1<'py, i64>,
    cells_y: PyReadonlyArray1<'py, i64>,
    locals: PyReadonlyArray2<'py, f32>,
    valid: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let net = StartLocationNet::load(Path::new(&weights_path))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let cx = cells_x.as_slice()?;
    let cy = cells_y.as_slice()?;
    let cells: Vec<(usize, usize)> = (0..START_CANDIDATES)
        .map(|i| (cx[i] as usize, cy[i] as usize))
        .collect();
    let feats = front_ai_core::StartFeatures {
        map_grid: map_grid.as_slice()?.to_vec(),
        candidate_tiles: vec![0; START_CANDIDATES],
        candidate_cells: cells,
        candidate_local: locals.as_slice()?.to_vec(),
        candidate_valid: valid.as_slice()?.to_vec(),
    };
    let logits = net.score_candidates(&feats);
    Ok(PyArray1::from_vec(py, logits))
}

/// Single-threaded pure-Rust inference latency benchmark (returns p50, p95, mean ms).
#[pyfunction]
fn bench_strategy_latency_ms<'py>(
    py: Python<'py>,
    weights_path: String,
    iters: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let net = StrategyNet::load(Path::new(&weights_path))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let mut obs = StrategyObs {
        global: [0.25f32; GLOBAL_DIM],
        entities: [[0.15f32; ENTITY_DIM]; MAX_ENTITIES],
        entity_ids: [0; MAX_ENTITIES],
        entity_valid: [true; MAX_ENTITIES],
        map_grid: vec![0.1f32; MAP_CH * MAP_GRID * MAP_GRID],
        mil_mask: [true; NUM_MIL_ACTIONS],
        ratio_mask: [true; NUM_RATIO_ACTIONS],
        econ_mask: [true; NUM_ECON_ACTIONS],
        special_mask: [true; NUM_SPECIAL_ACTIONS],
        troops: 250_000.0,
        tn_needs_boat: false,
    };
    for i in 0..MAX_ENTITIES {
        obs.entity_ids[i] = (i + 1) as u16;
    }
    // Warmup
    for _ in 0..10 {
        std::hint::black_box(net.select_greedy(&obs));
    }
    let n = iters.max(20);
    let mut times = Vec::with_capacity(n);
    for _ in 0..n {
        let t0 = std::time::Instant::now();
        std::hint::black_box(net.select_greedy(&obs));
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let mean = times.iter().sum::<f64>() / (times.len() as f64);
    let p50 = times[times.len() / 2];
    let p95 = times[((times.len() as f64) * 0.95).floor().min((times.len() - 1) as f64) as usize];
    let d = PyDict::new(py);
    d.set_item("is_v6", net.is_v6())?;
    d.set_item("is_v7", net.is_v7())?;
    d.set_item("mean_ms", mean)?;
    d.set_item("p50_ms", p50)?;
    d.set_item("p95_ms", p95)?;
    Ok(d)
}

#[pymodule]
fn front_sim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecFrontEnv>()?;
    m.add_class::<EvalVecEnv>()?;
    m.add_function(wrap_pyfunction!(collect_start_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_rust_agent, m)?)?;
    m.add_function(wrap_pyfunction!(rust_forward_strategy, m)?)?;
    m.add_function(wrap_pyfunction!(rust_forward_start, m)?)?;
    m.add_function(wrap_pyfunction!(bench_strategy_latency_ms, m)?)?;
    Ok(())
}
