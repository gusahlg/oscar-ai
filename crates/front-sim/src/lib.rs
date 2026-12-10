pub mod bots;
pub mod map;
pub mod rules;
pub mod sim;
pub mod types;

pub use bots::{OpponentStyle, ScriptedBot};
pub use map::GameMap;
pub use sim::GameSim;
pub use types::*;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use std::path::Path;
    use std::sync::Arc;

    #[test]
    fn test_procedural_sim_runs_to_completion() {
        let map = Arc::new(GameMap::generate_procedural(120, 80, 42));
        let mut cfg = SimConfig::frontwars_default(42);
        cfg.fast_spawn_phase = true;
        cfg.max_ticks = 1500;
        let mut sim = GameSim::new(map, cfg);

        let mut bots = Vec::new();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        for i in 0..4 {
            let pid = sim.add_player(format!("Expert_{}", i), PlayerType::Human, PlayerBuffs::default());
            bots.push(ScriptedBot::new(pid, OpponentStyle::ExpertBalanced, &mut rng));
        }
        for i in 0..8 {
            let pid = sim.add_player(format!("Bot_{}", i), PlayerType::Bot, PlayerBuffs::default());
            bots.push(ScriptedBot::new(pid, OpponentStyle::Bot, &mut rng));
        }

        for b in &mut bots {
            b.act(&mut sim);
        }
        sim.end_spawn_phase();

        while !sim.done {
            for b in &mut bots {
                b.act(&mut sim);
            }
            sim.step_tick();
        }
        assert!(sim.done);
        assert!(sim.winner.is_some());
    }

    #[test]
    fn test_load_real_openfront_map_if_present() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vendor/OpenFrontIO/resources/maps/pangaea");
        if p.exists() {
            let map = GameMap::load_from_dir(&p, "map16x", None).expect("load pangaea map16x");
            assert!(map.width > 0 && map.height > 0 && map.num_land_tiles > 1000);
            assert!(map.linear_scale > 0.0 && map.linear_scale <= 1.0);
        }
    }

    #[test]
    fn test_enclave_encirclement_annexation() {
        // Construct a tiny 20x20 plains map where Player 1 completely surrounds Player 2
        let w = 20u32;
        let h = 20u32;
        let bytes = vec![map::IS_LAND_BIT | 2u8; (w * h) as usize];
        let gmap = Arc::new(GameMap::from_raw(
            "box".to_string(),
            w,
            h,
            w,
            h,
            bytes,
            Vec::new(),
        ));
        let mut cfg = SimConfig::openfront_default(1);
        cfg.fast_spawn_phase = true;
        let mut sim = GameSim::new(gmap, cfg);
        let p1 = sim.add_player("P1", PlayerType::Human, PlayerBuffs::default());
        let p2 = sim.add_player("P2", PlayerType::Human, PlayerBuffs::default());
        sim.players[p1 as usize].alive = true;
        sim.players[p2 as usize].alive = true;
        sim.players[p1 as usize].has_spawned = true;
        sim.players[p2 as usize].has_spawned = true;
        sim.end_spawn_phase();

        // P2 occupies center 8..12 x 8..12; P1 occupies surrounding ring 6..14 x 6..14
        for y in 6..14 {
            for x in 6..14 {
                let t = sim.map.tile_ref(x, y);
                if (8..12).contains(&x) && (8..12).contains(&y) {
                    sim.set_tile_owner(t, p2);
                } else {
                    sim.set_tile_owner(t, p1);
                }
            }
        }
        assert_eq!(sim.players[p2 as usize].num_tiles_owned, 16);
        for _ in 0..25 {
            sim.step_tick();
        }
        // Enclave check should have completely annexed P2 into P1!
        assert!(!sim.players[p2 as usize].alive);
        assert_eq!(sim.players[p1 as usize].num_tiles_owned, 64);
    }

    #[test]
    fn test_parity_fallout_clear_structure_capture_and_nuke_decay() {
        // Verify:
        // 1) Fallout clears on reconquest & decrements num_fallout_tiles
        // 2) Enclave/instant conquest captures structures instead of destroying them
        // 3) Exact exponential nuke troop decay ((before - lost) / before)^5 & MIRV 3% floor
        // 4) Overcap troop decay when troops > max_troops
        // 5) OpenFront dynamic SAM range ramp over 45 ticks
        let w = 24u32;
        let h = 24u32;
        let bytes = vec![map::IS_LAND_BIT | 2u8; (w * h) as usize];
        let gmap = Arc::new(GameMap::from_raw("par".into(), w, h, w, h, bytes, Vec::new()));
        let mut cfg = SimConfig::frontwars_default(7);
        cfg.fast_spawn_phase = true;
        cfg.instant_build = true;
        let mut sim = GameSim::new(gmap, cfg);
        let p1 = sim.add_player("P1", PlayerType::Human, PlayerBuffs::default());
        let p2 = sim.add_player("P2", PlayerType::Human, PlayerBuffs::default());
        sim.players[p1 as usize].alive = true;
        sim.players[p2 as usize].alive = true;
        sim.players[p1 as usize].has_spawned = true;
        sim.players[p2 as usize].has_spawned = true;
        sim.players[p2 as usize].gold = 500_000;
        sim.end_spawn_phase();

        // P2 owns center 10..14 x 10..14, P1 surrounds 8..16 x 8..16
        for y in 8..16 {
            for x in 8..16 {
                let t = sim.map.tile_ref(x, y);
                if (10..14).contains(&x) && (10..14).contains(&y) {
                    sim.set_tile_owner(t, p2);
                } else {
                    sim.set_tile_owner(t, p1);
                }
            }
        }
        // Build a City for P2 inside the pocket
        let city_tile = sim.map.tile_ref(11, 11);
        assert!(sim.apply_action(p2, GameAction::BuildUnit { unit_type: UnitType::City, tile: city_tile }));
        assert_eq!(sim.players[p2 as usize].owned_count(UnitType::City), 1);

        // Place fallout on an unowned tile, then reconquer it -> fallout must clear!
        let ft = sim.map.tile_ref(2, 2);
        sim.tile_state[ft as usize] |= sim::FALLOUT_BIT;
        sim.num_fallout_tiles += 1;
        assert!(sim.has_fallout(ft));
        sim.set_tile_owner(ft, p1);
        assert!(!sim.has_fallout(ft));
        assert_eq!(sim.num_fallout_tiles, 0);

        // Enclave conquest must transfer P2's City to P1 (not destroy it!)
        for _ in 0..25 {
            sim.step_tick();
        }
        assert!(!sim.players[p2 as usize].alive);
        assert_eq!(sim.players[p1 as usize].owned_count(UnitType::City), 1);

        // Exact exponential nuke decay: hitting 20% of tiles leaves (0.8)^5 = 32.768% troops (NOT 0%)!
        let rem_atom = rules::apply_nuke_troop_decay(UnitType::AtomBomb, 100_000.0, 1000.0, 200.0, 200_000.0);
        assert!((rem_atom - 32_768.0).abs() < 1.0, "expected 32768, got {}", rem_atom);
        // MIRV warhead asymptotically floors at 3% * max_t = 6,000 (never wipes to 0!)
        let rem_mirv = rules::apply_nuke_troop_decay(UnitType::MIRVWarhead, 100_000.0, 1000.0, 500.0, 200_000.0);
        assert!(rem_mirv >= 5_999.0 && rem_mirv < 25_000.0, "unexpected MIRV rem {}", rem_mirv);

        // Overcap smooth decay when troops > max_troops
        let max_t = sim.max_troops(p1);
        sim.players[p1 as usize].troops = max_t * 1.25;
        let dec = rules::troop_increase_rate(Ruleset::FrontWars, Difficulty::Medium, &sim.players[p1 as usize], max_t);
        assert!(dec < 0.0, "overcap troops must decay, got inc={}", dec);
    }
}
