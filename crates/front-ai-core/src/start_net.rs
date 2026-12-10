use crate::weights::{silu_inplace, Conv2dLayer, LayerNormLayer, LinearLayer, WeightStore};
use anyhow::Result;
use front_sim::{GameMap, GameSim, PlayerId, TerrainType, TileRef};
use std::collections::VecDeque;
use std::path::Path;

pub const START_GRID: usize = 32;
pub const START_MAP_CH: usize = 9;
pub const START_LOCAL_DIM: usize = 16;
pub const START_CANDIDATES: usize = 64;

#[derive(Debug, Clone)]
pub struct StartFeatures {
    /// `[9, 32, 32]` global spatial map channels
    pub map_grid: Vec<f32>,
    /// Up to 64 legal full-resolution candidate tiles
    pub candidate_tiles: Vec<TileRef>,
    /// Cell coordinates `(cx, cy)` in `0..32` for each candidate
    pub candidate_cells: Vec<(usize, usize)>,
    /// `[START_CANDIDATES, 16]` exact high-resolution local features
    pub candidate_local: Vec<f32>,
    /// `[START_CANDIDATES]` validity mask
    pub candidate_valid: Vec<bool>,
}

/// Extract global `9x32x32` spatial tensor + `64` diverse legal high-resolution candidates
/// using ONLY information visible at spawn decision time (current claims + remaining spawn time).
pub fn extract_start_features(
    map: &GameMap,
    existing_spawns: &[TileRef],
    occupied_owners: &[u16],
    remaining_spawn_frac: f32,
    exclude_owner: Option<PlayerId>,
) -> StartFeatures {
    let g = START_GRID;
    let gg = g * g;
    let mut map_grid = vec![0.0f32; START_MAP_CH * gg];
    let mut cell_total = vec![0.0f32; gg];

    let w = map.width as usize;
    let h = map.height as usize;
    // Sample grid cells cleanly (stride on huge full-res maps so extraction stays < 1ms!)
    let stride_x = (w / 128).max(1);
    let stride_y = (h / 128).max(1);

    for y in (0..h).step_by(stride_y) {
        let cy = ((y * g) / h).min(g - 1);
        for x in (0..w).step_by(stride_x) {
            let cx = ((x * g) / w).min(g - 1);
            let ci = cy * g + cx;
            cell_total[ci] += 1.0;
            let tr = map.tile_ref(x as u32, y as u32);
            if map.is_land(tr) {
                map_grid[0 * gg + ci] += 1.0;
                match map.terrain_type(tr) {
                    TerrainType::Plains => map_grid[1 * gg + ci] += 1.0,
                    TerrainType::Highland => map_grid[2 * gg + ci] += 1.0,
                    TerrainType::Mountain => map_grid[3 * gg + ci] += 1.0,
                    _ => {}
                }
                if map.is_ocean_shore(tr) {
                    map_grid[4 * gg + ci] += 1.0;
                }
            } else {
                map_grid[5 * gg + ci] += 1.0;
            }
        }
    }

    for ci in 0..gg {
        let tot = cell_total[ci].max(1.0);
        for ch in 0..6 {
            map_grid[ch * gg + ci] /= tot;
        }
        let cx = ci % g;
        let cy = ci / g;
        let nx = (cx as f32 + 0.5) / (g as f32);
        let ny = (cy as f32 + 0.5) / (g as f32);
        // Ch 6: periphery score (0 at center, ~1 at corners)
        map_grid[6 * gg + ci] = (((nx - 0.5).powi(2) + (ny - 0.5).powi(2)).sqrt() * 1.414).min(1.0);
    }

    // Ch 7: claimed enemy spawns heat map (Gaussian falloff around `30 * linear_scale`)
    let excl_r_cells = (((30.0 * map.linear_scale) as f32) / (map.width.max(map.height) as f32) * (g as f32)).max(1.2);
    for &sp in existing_spawns {
        let (sx, sy) = map.coords(sp);
        let scx = (sx as f32 / map.width as f32) * (g as f32);
        let scy = (sy as f32 / map.height as f32) * (g as f32);
        for cy in 0..g {
            for cx in 0..g {
                let dx = (cx as f32 + 0.5) - scx;
                let dy = (cy as f32 + 0.5) - scy;
                let d2 = (dx * dx + dy * dy) / (excl_r_cells * excl_r_cells);
                if d2 < 9.0 {
                    map_grid[7 * gg + cy * g + cx] =
                        (map_grid[7 * gg + cy * g + cx] + (-0.5 * d2).exp()).min(2.0);
                }
            }
        }
    }

    // Ch 8: 3x3 smoothed open land density (high where open land has low claim heat)
    for cy in 0..g {
        for cx in 0..g {
            let mut sum = 0.0f32;
            let mut cnt = 0.0f32;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < g as isize && ny < g as isize {
                        let ni = (ny as usize) * g + (nx as usize);
                        let open = (map_grid[0 * gg + ni] - 0.5 * map_grid[7 * gg + ni]).max(0.0);
                        sum += open;
                        cnt += 1.0;
                    }
                }
            }
            map_grid[8 * gg + cy * g + cx] = sum / cnt.max(1.0);
        }
    }

    // Generate up to START_CANDIDATES diverse legal full-resolution candidate tiles!
    // Partition map into 8x8 macro-regions and pick the best legal land tile in each region,
    // ensuring every continent, coast, peninsula, and interior is represented without aliasing.
    let mut candidate_tiles = vec![0u32; START_CANDIDATES];
    let mut candidate_cells = vec![(0usize, 0usize); START_CANDIDATES];
    let mut candidate_local = vec![0.0f32; START_CANDIDATES * START_LOCAL_DIM];
    let mut candidate_valid = vec![false; START_CANDIDATES];

    let min_d = map.scaled_radius(30.0) as f32;
    let mut ocean_comp_sizes: [u32; 256] = [0; 256];
    let mut total_water = 0u32;
    let w_step = (map.len() / 8192).max(1);
    for i in (0..map.len()).step_by(w_step) {
        let c = map.water_comp[i];
        if c > 0 {
            total_water += 1;
            let slot = (c as usize).min(255);
            ocean_comp_sizes[slot] += 1;
        }
    }

    // Fast connected-landmass component labeling on a <= 128x128 proxy grid (< 0.1ms even on 2000x1000 maps!)
    // so StartLocationNet knows exact connected continent fraction AND computes same-landmass Voronoi!
    let cw = w.min(128);
    let ch = h.min(128);
    let mut comp_grid = vec![0u16; cw * ch];
    let mut is_land_proxy = vec![false; cw * ch];
    for py in 0..ch {
        let my = ((py * h) / ch).min(h - 1) as u32;
        for px in 0..cw {
            let mx = ((px * w) / cw).min(w - 1) as u32;
            is_land_proxy[py * cw + px] = map.is_land(map.tile_ref(mx, my));
        }
    }
    let mut comp_sizes: Vec<u32> = vec![0]; // 1-indexed
    let mut total_proxy_land = 0u32;
    let mut bfs_q = VecDeque::new();
    for start in 0..(cw * ch) {
        if !is_land_proxy[start] || comp_grid[start] != 0 {
            continue;
        }
        let cid = comp_sizes.len().min(u16::MAX as usize) as u16;
        let mut sz = 0u32;
        comp_grid[start] = cid;
        bfs_q.push_back(start);
        while let Some(u) = bfs_q.pop_front() {
            sz += 1;
            let ux = u % cw;
            let uy = u / cw;
            for (nx, ny) in [
                (ux.wrapping_sub(1), uy),
                (ux + 1, uy),
                (ux, uy.wrapping_sub(1)),
                (ux, uy + 1),
            ] {
                if nx < cw && ny < ch {
                    let ni = ny * cw + nx;
                    if is_land_proxy[ni] && comp_grid[ni] == 0 {
                        comp_grid[ni] = cid;
                        bfs_q.push_back(ni);
                    }
                }
            }
        }
        total_proxy_land += sz;
        if comp_sizes.len() <= cid as usize {
            comp_sizes.push(sz);
        } else {
            comp_sizes[cid as usize] += sz;
        }
    }
    let land_comp_of = |tile: TileRef| -> (u16, f32) {
        let (tx, ty) = map.coords(tile);
        let px = (((tx as usize) * cw) / w).min(cw - 1);
        let py = (((ty as usize) * ch) / h).min(ch - 1);
        let mut cid = comp_grid[py * cw + px];
        if cid == 0 {
            // Check 4-neighbors on proxy grid for thin coastal strips
            for (nx, ny) in [
                (px.wrapping_sub(1), py),
                (px + 1, py),
                (px, py.wrapping_sub(1)),
                (px, py + 1),
            ] {
                if nx < cw && ny < ch && comp_grid[ny * cw + nx] != 0 {
                    cid = comp_grid[ny * cw + nx];
                    break;
                }
            }
        }
        let frac = if cid > 0 && total_proxy_land > 0 {
            (comp_sizes[cid as usize] as f32) / (total_proxy_land as f32)
        } else {
            0.0
        };
        (cid, frac)
    };

    // Pre-sample ~256 land tiles across the map with their connected-landmass ID for exact same-landmass Voronoi!
    let voronoi_samples: Vec<(f32, f32, f32, u16)> = {
        let mut v = Vec::with_capacity(260);
        if !map.land_tiles.is_empty() {
            let vstep = (map.land_tiles.len() / 256).max(1);
            for &lt in map.land_tiles.iter().step_by(vstep) {
                let (lx, ly) = map.coords(lt);
                let (cid, _) = land_comp_of(lt);
                let w_terrain = match map.terrain_type(lt) {
                    TerrainType::Plains => 1.25f32,
                    TerrainType::Highland => 0.85f32,
                    TerrainType::Mountain => 0.35f32,
                    _ => 0.0f32,
                };
                v.push((lx as f32, ly as f32, w_terrain, cid));
            }
        }
        v
    };
    let existing_coords: Vec<(f32, f32, u16)> = existing_spawns
        .iter()
        .map(|&sp| {
            let (sx, sy) = map.coords(sp);
            let (cid, _) = land_comp_of(sp);
            (sx as f32, sy as f32, cid)
        })
        .collect();
    // Precompute squared distance from each Voronoi sample to the nearest already-existing spawn on the SAME landmass
    let voronoi_nearest_d2: Vec<f32> = voronoi_samples
        .iter()
        .map(|&(lx, ly, _, scid)| {
            existing_coords
                .iter()
                .filter(|&&(_, _, ecid)| ecid == scid)
                .map(|&(sx, sy, _)| (lx - sx) * (lx - sx) + (ly - sy) * (ly - sy))
                .fold(f32::INFINITY, f32::min)
        })
        .collect();

    let regions = 8usize;
    let mut out_idx = 0usize;

    let is_tile_free = |t: TileRef| -> bool {
        if !map.is_land(t) {
            return false;
        }
        let ow = occupied_owners[t as usize] & 0x0FFF;
        ow == 0 || Some(ow) == exclude_owner
    };

    for ry in 0..regions {
        for rx in 0..regions {
            if out_idx >= START_CANDIDATES {
                break;
            }
            let x0 = (rx * w) / regions;
            let x1 = ((rx + 1) * w) / regions;
            let y0 = (ry * h) / regions;
            let y1 = ((ry + 1) * h) / regions;

            // Scan a 7x7 grid inside this macro-region to find the best legal tile (prefer plains + open land)
            let mut best_cand: Option<(f32, TileRef)> = None;
            let sx = ((x1 - x0) / 7).max(1);
            let sy = ((y1 - y0) / 7).max(1);
            let mut y = y0 + sy / 2;
            while y < y1 {
                let mut x = x0 + sx / 2;
                while x < x1 {
                    let tr = map.tile_ref(x as u32, y as u32);
                    if is_tile_free(tr) {
                        let base = match map.terrain_type(tr) {
                            TerrainType::Plains => 3.8,
                            TerrainType::Highland => 1.5,
                            TerrainType::Mountain => -1.5,
                            _ => -5.0,
                        };
                        let mut nbuf = [0u32; 4];
                        let nn = map.neighbors4(tr, &mut nbuf);
                        let free_nbrs = nbuf[..nn].iter().filter(|&&nb| is_tile_free(nb)).count();
                        // Avoid tiny 1-2 neighbor spits, gently prefer full land interior while allowing good coast
                        let clearance_bonus = match free_nbrs {
                            4 => 1.5,
                            3 => 0.8,
                            2 => -1.0,
                            _ => -3.5,
                        };
                        let mut near_pen = 0.0f32;
                        for &sp in existing_spawns {
                            let d = (map.dist_sq(tr, sp) as f32).sqrt();
                            if d < min_d {
                                near_pen -= 8.0;
                            }
                        }
                        let (_, comp_frac) = land_comp_of(tr);
                        let sc = base + clearance_bonus + near_pen + comp_frac.min(0.35) * 8.0;
                        if best_cand.map_or(true, |(bs, _)| sc > bs) {
                            best_cand = Some((sc, tr));
                        }
                    }
                    x += sx;
                }
                y += sy;
            }

            if let Some((_, tile)) = best_cand {
                let (tx, ty) = map.coords(tile);
                let (cand_comp, cand_comp_frac) = land_comp_of(tile);
                let cx = (((tx as usize) * g) / w).min(g - 1);
                let cy = (((ty as usize) * g) / h).min(g - 1);
                candidate_tiles[out_idx] = tile;
                candidate_cells[out_idx] = (cx, cy);
                candidate_valid[out_idx] = true;

                let feats = compute_candidate_local_features(
                    map,
                    tile,
                    cand_comp,
                    cand_comp_frac,
                    existing_spawns,
                    occupied_owners,
                    exclude_owner,
                    remaining_spawn_frac,
                    min_d,
                    &ocean_comp_sizes,
                    total_water,
                    &voronoi_samples,
                    &voronoi_nearest_d2,
                );
                let off = out_idx * START_LOCAL_DIM;
                candidate_local[off..off + START_LOCAL_DIM].copy_from_slice(&feats);
                out_idx += 1;
            }
        }
    }

    // Filter out pure-Mountain dead-zones (e.g. Antarctica / Arctic mountains) and micro-islands
    // whenever healthy Plains/Highland mainland candidates exist (prevents OOD CNN extrapolation onto impassable ice/peaks!).
    let has_good_mainland = (0..out_idx).any(|i| {
        let off = i * START_LOCAL_DIM;
        let is_mtn = candidate_local[off + 2] > 0.5;
        let comp_f = candidate_local[off + 4];
        let mtn_ratio = candidate_local[off + 6];
        !is_mtn && mtn_ratio < 0.60 && comp_f >= 0.25
    });
    if has_good_mainland {
        for i in 0..out_idx {
            let off = i * START_LOCAL_DIM;
            let is_mtn = candidate_local[off + 2] > 0.5;
            let comp_f = candidate_local[off + 4];
            let mtn_ratio = candidate_local[off + 6];
            if is_mtn || mtn_ratio > 0.65 || comp_f < 0.20 {
                candidate_valid[i] = false;
            }
        }
    }

    StartFeatures {
        map_grid,
        candidate_tiles,
        candidate_cells,
        candidate_local,
        candidate_valid,
    }
}

pub fn extract_start_features_from_sim(sim: &GameSim, pid: PlayerId) -> StartFeatures {
    let existing: Vec<TileRef> = sim
        .players
        .iter()
        .skip(1)
        .filter(|p| p.id != pid && p.has_spawned)
        .filter_map(|p| p.spawn_tile)
        .collect();
    let rem_frac = if sim.spawn_phase_active && sim.config.spawn_phase_ticks > 0 {
        (sim.config.spawn_phase_ticks.saturating_sub(sim.tick) as f32)
            / (sim.config.spawn_phase_ticks as f32)
    } else {
        0.0
    };
    extract_start_features(&sim.map, &existing, &sim.tile_state, rem_frac, Some(pid))
}

#[allow(clippy::too_many_arguments)]
fn compute_candidate_local_features(
    map: &GameMap,
    tile: TileRef,
    cand_comp: u16,
    cand_comp_frac: f32,
    existing_spawns: &[TileRef],
    occupied_owners: &[u16],
    exclude_owner: Option<PlayerId>,
    remaining_spawn_frac: f32,
    min_d: f32,
    ocean_comp_sizes: &[u32; 256],
    total_water: u32,
    voronoi_samples: &[(f32, f32, f32, u16)],
    voronoi_nearest_d2: &[f32],
) -> [f32; START_LOCAL_DIM] {
    let mut f = [0.0f32; START_LOCAL_DIM];
    let (tx, ty) = map.coords(tile);

    // 0..3: Terrain one-hot (Plains, Highland, Mountain)
    match map.terrain_type(tile) {
        TerrainType::Plains => f[0] = 1.0,
        TerrainType::Highland => f[1] = 1.0,
        TerrainType::Mountain => f[2] = 1.0,
        _ => {}
    }

    // Scan local disk of radius ~24 full-map tiles (scaled)
    let r = map.scaled_radius(24.0).round().max(4.0) as i32;
    let step = (r / 4).max(1) as usize;
    let mut tot = 0.0f32;
    let mut land = 0.0f32;
    let mut free_land = 0.0f32;
    let mut plains = 0.0f32;
    let mut mtn = 0.0f32;
    let mut ocean_hits = 0.0f32;
    let mut max_wcomp_frac = 0.0f32;
    let mut boundary_choke = 0.0f32;
    let mut boundary_tot = 0.0f32;

    for dy in (-r..=r).step_by(step) {
        for dx in (-r..=r).step_by(step) {
            let d2 = dx * dx + dy * dy;
            if d2 > r * r {
                continue;
            }
            let nx = tx as i32 + dx;
            let ny = ty as i32 + dy;
            let is_ring = d2 >= (r * r * 6) / 10;
            if is_ring {
                boundary_tot += 1.0;
            }
            if nx < 0 || ny < 0 || nx >= map.width as i32 || ny >= map.height as i32 {
                if is_ring {
                    boundary_choke += 1.0;
                }
                continue;
            }
            tot += 1.0;
            let tr = map.tile_ref(nx as u32, ny as u32);
            if map.is_land(tr) {
                land += 1.0;
                let ow = occupied_owners[tr as usize] & 0x0FFF;
                if ow == 0 || Some(ow) == exclude_owner {
                    free_land += 1.0;
                }
                match map.terrain_type(tr) {
                    TerrainType::Plains => plains += 1.0,
                    TerrainType::Mountain => {
                        mtn += 1.0;
                        if is_ring {
                            boundary_choke += 1.0;
                        }
                    }
                    _ => {}
                }
            } else {
                if is_ring {
                    boundary_choke += 1.0;
                }
                if map.is_ocean(tr) {
                    ocean_hits += 1.0;
                }
                let wc = map.water_comp[tr as usize];
                if wc > 0 && total_water > 0 {
                    let frac = (ocean_comp_sizes[(wc as usize).min(255)] as f32) / (total_water as f32);
                    if frac > max_wcomp_frac {
                        max_wcomp_frac = frac;
                    }
                }
            }
        }
    }

    // 3: Local free land clearance ratio
    f[3] = free_land / tot.max(1.0);

    // 4: Exact connected landmass fraction (catches isolated islands like Greenland/Madagascar/Baffin Island!)
    f[4] = (cand_comp_frac * 2.5).min(1.0);

    // 5: Plains ratio of local land
    f[5] = plains / land.max(1.0);
    // 6: Mountain ratio of local land
    f[6] = mtn / land.max(1.0);
    // 7: Local ocean access fraction (coastal!)
    f[7] = (ocean_hits / tot.max(1.0)).min(1.0);

    // 8: Medium-range open Plains & land corridor (radius ~75 full-map tiles -> huge expansion rooms like Russia/Plains!)
    let r_med = map.scaled_radius(75.0).round().max(10.0) as i32;
    let step_med = (r_med / 4).max(1) as usize;
    let mut med_tot = 0.0f32;
    let mut med_open_plains = 0.0f32;
    for dy in (-r_med..=r_med).step_by(step_med) {
        for dx in (-r_med..=r_med).step_by(step_med) {
            if dx * dx + dy * dy > r_med * r_med {
                continue;
            }
            let nx = tx as i32 + dx;
            let ny = ty as i32 + dy;
            if nx < 0 || ny < 0 || nx >= map.width as i32 || ny >= map.height as i32 {
                continue;
            }
            med_tot += 1.0;
            let tr = map.tile_ref(nx as u32, ny as u32);
            if map.is_land(tr) {
                let ow = occupied_owners[tr as usize] & 0x0FFF;
                if ow == 0 || Some(ow) == exclude_owner {
                    med_open_plains += match map.terrain_type(tr) {
                        TerrainType::Plains => 1.0,
                        TerrainType::Highland => 0.65,
                        TerrainType::Mountain => 0.25,
                        _ => 0.0,
                    };
                }
            }
        }
    }
    f[8] = med_open_plains / med_tot.max(1.0);

    // 9: Periphery (distance from map center)
    let nx = (tx as f32) / (map.width as f32);
    let ny = (ty as f32) / (map.height as f32);
    f[9] = (((nx - 0.5).powi(2) + (ny - 0.5).powi(2)).sqrt() * 1.414).min(1.0);

    // 10 & 11: Distance to nearest existing spawn & crowd count within 3.5*min_d
    if existing_spawns.is_empty() {
        f[10] = 1.0;
        f[11] = 0.0;
    } else {
        let mut nearest = f32::INFINITY;
        let mut crowd = 0.0f32;
        for &sp in existing_spawns {
            let d = (map.dist_sq(tile, sp) as f32).sqrt();
            if d < nearest {
                nearest = d;
            }
            if d < min_d * 3.5 {
                crowd += 1.0;
            }
        }
        f[10] = (nearest / (min_d * 4.0)).clamp(0.0, 1.5);
        f[11] = (crowd / 5.0).min(1.5);
    }

    // 12: Remaining spawn phase fraction
    f[12] = remaining_spawn_frac;

    // 13: Exact SAME-LANDMASS Voronoi open-territory share (never credits unreachable land across oceans!)
    let txf = tx as f32;
    let tyf = ty as f32;
    if !voronoi_samples.is_empty() {
        let mut vor_w = 0.0f32;
        let mut tot_w = 0.0f32;
        let big_r2 = map.scaled_radius(180.0).powi(2) as f32;
        for (idx, &(lx, ly, wt, scid)) in voronoi_samples.iter().enumerate() {
            tot_w += wt;
            if scid != cand_comp || cand_comp == 0 {
                continue;
            }
            let d2 = (lx - txf) * (lx - txf) + (ly - tyf) * (ly - tyf);
            if voronoi_nearest_d2[idx].is_infinite() {
                if d2 <= big_r2 || existing_spawns.len() >= 2 {
                    vor_w += wt;
                }
            } else if d2 < voronoi_nearest_d2[idx] {
                vor_w += wt;
            }
        }
        f[13] = (vor_w / tot_w.max(1.0) * 2.5).min(1.5);
    }

    // 14: Largest adjacent water body ratio (1.0 = main ocean, ~0 = isolated pond)
    f[14] = max_wcomp_frac;
    // 15: Natural choke protection (water/mountain/edge ring fraction: sweet spot ~0.25-0.55)
    f[15] = boundary_choke / boundary_tot.max(1.0);

    f
}

/// Pure-Rust Start-Location Neural Network (`StartLocationNet`) matching PyTorch architecture 1:1.
#[derive(Debug, Clone)]
pub struct StartLocationNet {
    conv1: Conv2dLayer, // 9 -> 32, k=3, p=1
    conv2: Conv2dLayer, // 32 -> 32, k=3, p=1
    conv3: Conv2dLayer, // 32 -> 16, k=3, p=1
    fc1: LinearLayer,   // 32 (16 cnn + 16 local) -> 64
    ln1: LayerNormLayer,
    fc2: LinearLayer, // 64 -> 64
    ln2: LayerNormLayer,
    head: LinearLayer, // 64 -> 1
}

impl StartLocationNet {
    pub fn load(path: &Path) -> Result<Self> {
        let store = WeightStore::load(path)?;
        Self::from_store(&store)
    }

    pub fn from_store(store: &WeightStore) -> Result<Self> {
        Ok(Self {
            conv1: Conv2dLayer::from_store(store, "conv1", 1, 1)?,
            conv2: Conv2dLayer::from_store(store, "conv2", 1, 1)?,
            conv3: Conv2dLayer::from_store(store, "conv3", 1, 1)?,
            fc1: LinearLayer::from_store(store, "fc1")?,
            ln1: LayerNormLayer::from_store(store, "ln1")?,
            fc2: LinearLayer::from_store(store, "fc2")?,
            ln2: LayerNormLayer::from_store(store, "ln2")?,
            head: LinearLayer::from_store(store, "head")?,
        })
    }

    /// Score all 64 candidates (returns `[64]` raw logits; invalid slots set to `-1e9`).
    pub fn score_candidates(&self, feats: &StartFeatures) -> Vec<f32> {
        let (mut x1, h1, w1) = self.conv1.forward(&feats.map_grid, START_GRID, START_GRID);
        silu_inplace(&mut x1);
        let (mut x2, h2, w2) = self.conv2.forward(&x1, h1, w1);
        // Residual connection
        for i in 0..x2.len() {
            x2[i] += x1[i];
        }
        silu_inplace(&mut x2);
        let (mut emb_map, eh, ew) = self.conv3.forward(&x2, h2, w2);
        silu_inplace(&mut emb_map);
        let ehw = eh * ew;

        let mut logits = vec![-1e9f32; START_CANDIDATES];
        let mut inp = [0.0f32; 16 + START_LOCAL_DIM];
        for i in 0..START_CANDIDATES {
            if !feats.candidate_valid[i] {
                continue;
            }
            let (cx, cy) = feats.candidate_cells[i];
            let cell_idx = cy * ew + cx;
            for ch in 0..16 {
                inp[ch] = emb_map[ch * ehw + cell_idx];
            }
            let loff = i * START_LOCAL_DIM;
            inp[16..].copy_from_slice(&feats.candidate_local[loff..loff + START_LOCAL_DIM]);

            let mut h = self.fc1.forward(&inp);
            self.ln1.forward_inplace(&mut h);
            silu_inplace(&mut h);
            let mut h2 = self.fc2.forward(&h);
            self.ln2.forward_inplace(&mut h2);
            silu_inplace(&mut h2);
            logits[i] = self.head.forward(&h2)[0];
        }
        logits
    }

    pub fn pick_best_tile(&self, feats: &StartFeatures) -> Option<TileRef> {
        let logits = self.score_candidates(feats);
        logits
            .iter()
            .enumerate()
            .filter(|&(i, _)| feats.candidate_valid[i])
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| feats.candidate_tiles[i])
    }
}

/// Strong analytical heuristic scorer fallback (used before NN weights exist or for warm-start comparison).
pub fn heuristic_score_candidates(feats: &StartFeatures) -> Vec<f32> {
    let mut scores = vec![-1e9f32; START_CANDIDATES];
    for i in 0..START_CANDIDATES {
        if !feats.candidate_valid[i] {
            continue;
        }
        let off = i * START_LOCAL_DIM;
        let f = &feats.candidate_local[off..off + START_LOCAL_DIM];
        let plains = f[0];
        let mtn = f[2];
        let free_land = f[3];
        let reachable = f[4];
        let plains_ratio = f[5];
        let mtn_ratio = f[6];
        let ocean_access = f[7];
        let med_open_plains = f[8];
        let periphery = f[9];
        let dist_spawn = f[10];
        let crowd = f[11];
        let voronoi = f[13];
        let main_ocean = f[14];
        let choke = f[15];

        // Avoid isolated tiny islands strongly; favor huge open Plains + Voronoi + coast without hugging extreme map corners
        let island_pen = if reachable < 0.40 { -8.0 } else { 0.0 };
        let ocean_bonus = if ocean_access > 0.04 && ocean_access < 0.45 {
            2.2 * main_ocean
        } else {
            0.0
        };
        // Sweet spot for periphery: ~0.45..0.75 (avoid dead center crowding AND extreme corner boxing!)
        let periph_bonus = 1.6 * (1.0 - (periphery - 0.62).abs() * 1.6).max(-0.5);
        let choke_bonus = 1.0 * (1.0 - (choke - 0.30).abs() * 2.0).max(-0.5);

        scores[i] = plains * 2.2
            - mtn * 2.8
            + free_land * 4.2
            + reachable * 4.5
            + plains_ratio * 2.8
            - mtn_ratio * 2.4
            + med_open_plains * 6.0
            + voronoi * 3.2
            + ocean_bonus
            + periph_bonus
            + dist_spawn * 3.2
            - crowd * 2.6
            + choke_bonus
            + island_pen;
    }
    scores
}
