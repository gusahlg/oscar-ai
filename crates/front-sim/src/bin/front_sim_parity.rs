use clap::Parser;
use front_sim::{GameAction, GameMap, GameSim, PlayerBuffs, PlayerType, Ruleset, SimConfig, UnitType};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    map_dir: PathBuf,
    #[arg(long, default_value = "map")]
    variant: String,
    #[arg(long, default_value = "openfront")]
    ruleset: String,
    #[arg(long, default_value_t = 300)]
    ticks: u32,
}

#[derive(Serialize)]
struct ParitySnapshot {
    map_width: u32,
    map_height: u32,
    num_land_tiles: u32,
    p1_initial_tiles: u32,
    p1_max_troops_t0: f64,
    p1_troops_t100: f64,
    p1_troops_t200: f64,
    p1_gold_t200: u64,
    p1_tiles_after_tn_expand: u32,
    city_costs: Vec<u64>,
    port_costs_after_factory: Vec<u64>,
    mirv_costs: Vec<u64>,
    sam_ranges: Vec<f64>,
    dynamic_sam_range_mid: f64,
    overcap_troop_rate: f64,
    train_saturation_samples: Vec<f64>,
    train_gold_city_lvl3_self: u64,
    train_gold_factory_lvl3_self: u64,
    nuke_decay_atom_20pct: f64,
    attack_logic_plains_pvp: (f64, f64, f64),
    attack_logic_mountain_dp: (f64, f64, f64),
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let map = Arc::new(GameMap::load_from_dir(&args.map_dir, &args.variant, None)?);
    let ruleset = if args.ruleset == "frontwars" {
        Ruleset::FrontWars
    } else {
        Ruleset::OpenFront
    };
    let mut cfg = match ruleset {
        Ruleset::FrontWars => SimConfig::frontwars_default(12345),
        Ruleset::OpenFront => SimConfig::openfront_default(12345),
    };
    cfg.fast_spawn_phase = true;
    cfg.max_ticks = args.ticks + 100;

    let mut sim = GameSim::new(map.clone(), cfg);
    let p1 = sim.add_player("P1", PlayerType::Human, PlayerBuffs::default());
    // Add a distant second player so the 300-tick trajectory does not terminate on tick 10 (sole-survivor win)!
    let p2 = sim.add_player("P2", PlayerType::Human, PlayerBuffs::default());

    // Deterministic center-ish valid land spawn for P1 and distant spawn for P2
    let center_tile = map.land_tiles[map.land_tiles.len() / 2];
    let p2_tile = map.land_tiles[map.land_tiles.len() / 10];
    sim.spawn_player_at(p1, center_tile);
    sim.spawn_player_at(p2, p2_tile);
    sim.end_spawn_phase();

    let p1_initial_tiles = sim.players[p1 as usize].num_tiles_owned;
    let p1_max_troops_t0 = sim.max_troops(p1);

    let mut p1_troops_t100 = 0.0;
    let mut p1_troops_t200 = 0.0;
    let mut p1_gold_t200 = 0;

    for t in 1..=200 {
        sim.step_tick();
        if t == 100 {
            p1_troops_t100 = sim.players[p1 as usize].troops;
        }
        if t == 200 {
            p1_troops_t200 = sim.players[p1 as usize].troops;
            p1_gold_t200 = sim.players[p1 as usize].gold;
        }
    }

    // Expand into Terra Nullius with 30% troops for 100 ticks
    let send = (sim.players[p1 as usize].troops * 0.30) as u64;
    sim.apply_action(p1, GameAction::Attack { target: 0, troops: send });
    for _ in 0..100 {
        sim.step_tick();
    }
    let p1_tiles_after_tn_expand = sim.players[p1 as usize].num_tiles_owned;

    // Formula checks
    let mut dummy = front_sim::PlayerState::new(99, "D".into(), PlayerType::Human, PlayerBuffs::default());
    let mut city_costs = Vec::new();
    for i in 0..5 {
        dummy.units_owned.insert(UnitType::City, i);
        dummy.units_constructed.insert(UnitType::City, i);
        city_costs.push(front_sim::rules::unit_cost(ruleset, &dummy, UnitType::City, 0));
    }
    dummy.units_owned.insert(UnitType::Factory, 1);
    dummy.units_constructed.insert(UnitType::Factory, 1);
    let mut port_costs_after_factory = Vec::new();
    for i in 0..4 {
        dummy.units_owned.insert(UnitType::Port, i);
        dummy.units_constructed.insert(UnitType::Port, i);
        port_costs_after_factory.push(front_sim::rules::unit_cost(ruleset, &dummy, UnitType::Port, 0));
    }
    let mirv_costs: Vec<u64> = (0..3)
        .map(|k| front_sim::rules::unit_cost(ruleset, &dummy, UnitType::MIRV, k))
        .collect();
    let sam_ranges: Vec<f64> = (1..=5)
        .map(|lvl| front_sim::rules::sam_range_full(ruleset, lvl))
        .collect();
    let sample_sam = front_sim::StructureUnit {
        id: 1,
        unit_type: UnitType::SAMLauncher,
        owner: 1,
        tile: 0,
        level: 3,
        construction_ticks_left: 0,
        cooldown_queue: Vec::new(),
        trade_rejections: 0,
        last_train_tick: 0,
        upgrade_start_tick: Some(100),
        upgrade_start_range: front_sim::rules::sam_range_full(ruleset, 2),
        alive: true,
    };
    let dynamic_sam_range_mid = front_sim::rules::dynamic_sam_range_full(ruleset, &sample_sam, 122);
    let mut overcap_player =
        front_sim::PlayerState::new(98, "OC".into(), PlayerType::Human, PlayerBuffs::default());
    overcap_player.num_tiles_owned = 10_000;
    let overcap_max = front_sim::rules::max_troops(
        ruleset,
        front_sim::Difficulty::Hard,
        &overcap_player,
        0,
        1.0,
    );
    overcap_player.troops = overcap_max * 1.25;
    let overcap_troop_rate = front_sim::rules::troop_increase_rate(
        ruleset,
        front_sim::Difficulty::Hard,
        &overcap_player,
        overcap_max,
    );
    let train_saturation_samples: Vec<f64> = [0u32, 5, 12, 30]
        .iter()
        .map(|&n| front_sim::rules::openfront_train_saturation(n))
        .collect();
    let train_gold_city_lvl3_self =
        front_sim::rules::train_gold(ruleset, UnitType::City, true, false, 3, 1, 1.0);
    let train_gold_factory_lvl3_self =
        front_sim::rules::train_gold(ruleset, UnitType::Factory, true, false, 3, 1, 1.0);
    let nuke_decay_atom_20pct =
        front_sim::rules::apply_nuke_troop_decay(UnitType::AtomBomb, 100_000.0, 10_000.0, 2_000.0, 200_000.0);

    let o1 = front_sim::rules::compute_attack_logic(&front_sim::rules::AttackCalcInput {
        ruleset,
        terrain: front_sim::TerrainType::Plains,
        attack_troops: 50_000.0,
        attacker_type: PlayerType::Human,
        attacker_tiles: 10_000,
        attacker_efficiency_mult: 1.0,
        defender: Some(front_sim::rules::DefenderInfo {
            player_type: PlayerType::Human,
            num_tiles: 10_000,
            troops: 50_000.0,
            is_traitor: false,
        }),
        defender_has_defense_post: false,
        fallout_ratio: None,
        border_size: 40.0,
        linear_scale: 1.0,
        area_scale: 1.0,
    });
    let o2 = front_sim::rules::compute_attack_logic(&front_sim::rules::AttackCalcInput {
        ruleset,
        terrain: front_sim::TerrainType::Mountain,
        attack_troops: 50_000.0,
        attacker_type: PlayerType::Human,
        attacker_tiles: 10_000,
        attacker_efficiency_mult: 1.0,
        defender: Some(front_sim::rules::DefenderInfo {
            player_type: PlayerType::Human,
            num_tiles: 10_000,
            troops: 50_000.0,
            is_traitor: false,
        }),
        defender_has_defense_post: true,
        fallout_ratio: None,
        border_size: 40.0,
        linear_scale: 1.0,
        area_scale: 1.0,
    });

    let snap = ParitySnapshot {
        map_width: map.width,
        map_height: map.height,
        num_land_tiles: map.num_land_tiles,
        p1_initial_tiles,
        p1_max_troops_t0,
        p1_troops_t100,
        p1_troops_t200,
        p1_gold_t200,
        p1_tiles_after_tn_expand,
        city_costs,
        port_costs_after_factory,
        mirv_costs,
        sam_ranges,
        dynamic_sam_range_mid,
        overcap_troop_rate,
        train_saturation_samples,
        train_gold_city_lvl3_self,
        train_gold_factory_lvl3_self,
        nuke_decay_atom_20pct,
        attack_logic_plains_pvp: (o1.attacker_troop_loss, o1.defender_troop_loss, o1.tick_fraction),
        attack_logic_mountain_dp: (o2.attacker_troop_loss, o2.defender_troop_loss, o2.tick_fraction),
    };
    println!("{}", serde_json::to_string_pretty(&snap)?);
    Ok(())
}
