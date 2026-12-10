use crate::types::{TerrainType, TileRef};
use anyhow::{Context, Result};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand::SeedableRng;
use serde::Deserialize;
use std::collections::VecDeque;
use std::fs;
use std::path::Path;

pub const IS_LAND_BIT: u8 = 0x80;
pub const SHORELINE_BIT: u8 = 0x40;
pub const OCEAN_BIT: u8 = 0x20;
pub const MAGNITUDE_MASK: u8 = 0x1F;
pub const IMPASSABLE_MAGNITUDE: u8 = 31;

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestDim {
    pub width: u32,
    pub height: u32,
    pub num_land_tiles: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestNation {
    pub name: String,
    pub coordinates: Option<[u32; 2]>,
    #[serde(default = "default_strength")]
    pub strength: f64,
}

fn default_strength() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct MapManifest {
    pub name: String,
    pub map: ManifestDim,
    pub mini_map: Option<ManifestDim>,
    pub map4x: Option<ManifestDim>,
    pub map16x: Option<ManifestDim>,
    #[serde(default)]
    pub nations: Vec<ManifestNation>,
}

#[derive(Debug, Clone)]
pub struct NationSpawn {
    pub name: String,
    pub x: u32,
    pub y: u32,
    pub strength: f64,
}

#[derive(Debug, Clone)]
pub struct GameMap {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// Full-resolution reference dimensions (for scale-invariant radii/combat)
    pub ref_width: u32,
    pub ref_height: u32,
    pub linear_scale: f64,
    pub area_scale: f64,
    /// True when native reference dimensions correspond to Compact (`map4x`) scale rather than Normal (`map`)
    pub is_compact_scale: bool,
    pub terrain_bytes: Vec<u8>,
    pub num_land_tiles: u32,
    /// Water connected component ID (0 = land/impassable, >=1 = water component)
    pub water_comp: Vec<u16>,
    /// Precomputed list of all passable land tiles
    pub land_tiles: Vec<TileRef>,
    /// Precomputed list of all shore land tiles (adjacent to water)
    pub shore_tiles: Vec<TileRef>,
    pub nations: Vec<NationSpawn>,
}

impl GameMap {
    /// Load a real OpenFrontIO or FrontWars map directory with NATIVE 1:1 coordinate physics
    /// (`ref_width = dims.width, ref_height = dims.height`, `linear_scale = 1.0`, `area_scale = 1.0`).
    /// Matches live `@openfront/engine`, which applies unscaled pixel constants (`structureMinDist = 15`,
    /// `samRange = 70`, `maxTroops(numTilesOwned)`) directly to whichever variant (`map` or `map4x`) is active!
    pub fn load_from_dir_native(dir: &Path, variant: &str) -> Result<Self> {
        let manifest_path = dir.join("manifest.json");
        let manifest_str = fs::read_to_string(&manifest_path)
            .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
        let manifest: MapManifest = serde_json::from_str(&manifest_str)
            .with_context(|| format!("Failed to parse {}", manifest_path.display()))?;

        let (bin_name, dims) = match variant {
            "map16x" if manifest.map16x.is_some() => ("map16x.bin", manifest.map16x.as_ref().unwrap()),
            "map4x" if manifest.map4x.is_some() => ("map4x.bin", manifest.map4x.as_ref().unwrap()),
            "mini_map" if manifest.mini_map.is_some() => ("mini_map.bin", manifest.mini_map.as_ref().unwrap()),
            _ => ("map.bin", &manifest.map),
        };

        let bin_path = dir.join(bin_name);
        let raw = fs::read(&bin_path)
            .with_context(|| format!("Failed to read {}", bin_path.display()))?;
        let expected_len = (dims.width as usize) * (dims.height as usize);
        anyhow::ensure!(
            raw.len() == expected_len,
            "Map {} length mismatch: got {}, expected {} ({}x{})",
            bin_path.display(),
            raw.len(),
            expected_len,
            dims.width,
            dims.height
        );

        let base_scale_x = (dims.width as f64) / (manifest.map.width.max(1) as f64);
        let base_scale_y = (dims.height as f64) / (manifest.map.height.max(1) as f64);
        let nations: Vec<NationSpawn> = manifest
            .nations
            .iter()
            .filter_map(|n| {
                let [cx, cy] = n.coordinates?;
                let sx = ((cx as f64) * base_scale_x).floor() as u32;
                let sy = ((cy as f64) * base_scale_y).floor() as u32;
                Some(NationSpawn {
                    name: n.name.clone(),
                    x: sx.min(dims.width.saturating_sub(1)),
                    y: sy.min(dims.height.saturating_sub(1)),
                    strength: n.strength,
                })
            })
            .collect();

        let mut m = Self::from_raw(
            manifest.name.clone(),
            dims.width,
            dims.height,
            dims.width,
            dims.height,
            raw,
            nations,
        );
        m.is_compact_scale = variant == "map4x" || (dims.width * dims.height * 2 <= manifest.map.width * manifest.map.height);
        Ok(m)
    }

    /// Load a real OpenFrontIO or FrontWars map directory.
    /// `variant`: `"map"`, `"mini_map"`, `"map4x"`, or `"map16x"` (falls back to `"map"` if missing).
    /// `max_dim`: if `Some(m)` and `max(w, h) > m`, downsamples cleanly while preserving `linear_scale`
    /// relative to either `manifest.map` (`Normal`, `compact_ref=false`) or `manifest.map4x` (`Compact`, `compact_ref=true`).
    pub fn load_from_dir(dir: &Path, variant: &str, max_dim: Option<u32>) -> Result<Self> {
        Self::load_from_dir_with_ref(dir, variant, max_dim, false)
    }

    pub fn load_from_dir_with_ref(
        dir: &Path,
        variant: &str,
        max_dim: Option<u32>,
        compact_ref: bool,
    ) -> Result<Self> {
        let manifest_path = dir.join("manifest.json");
        let manifest_str = fs::read_to_string(&manifest_path)
            .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
        let manifest: MapManifest = serde_json::from_str(&manifest_str)
            .with_context(|| format!("Failed to parse {}", manifest_path.display()))?;

        let (bin_name, dims) = match variant {
            "map16x" if manifest.map16x.is_some() => ("map16x.bin", manifest.map16x.as_ref().unwrap()),
            "map4x" if manifest.map4x.is_some() => ("map4x.bin", manifest.map4x.as_ref().unwrap()),
            "mini_map" if manifest.mini_map.is_some() => ("mini_map.bin", manifest.mini_map.as_ref().unwrap()),
            _ => ("map.bin", &manifest.map),
        };

        let bin_path = dir.join(bin_name);
        let raw = fs::read(&bin_path)
            .with_context(|| format!("Failed to read {}", bin_path.display()))?;
        let expected_len = (dims.width as usize) * (dims.height as usize);
        anyhow::ensure!(
            raw.len() == expected_len,
            "Map {} length mismatch: got {}, expected {} ({}x{})",
            bin_path.display(),
            raw.len(),
            expected_len,
            dims.width,
            dims.height
        );

        let (ref_w, ref_h, is_compact) = if compact_ref {
            if let Some(ref m4) = manifest.map4x {
                (m4.width, m4.height, true)
            } else {
                ((manifest.map.width / 2).max(16), (manifest.map.height / 2).max(16), true)
            }
        } else {
            (manifest.map.width, manifest.map.height, false)
        };

        // Manifest nation coordinates are always in `manifest.map` pixel space!
        let base_scale_x = (dims.width as f64) / (manifest.map.width.max(1) as f64);
        let base_scale_y = (dims.height as f64) / (manifest.map.height.max(1) as f64);

        let nations: Vec<NationSpawn> = manifest
            .nations
            .iter()
            .filter_map(|n| {
                let [cx, cy] = n.coordinates?;
                let sx = ((cx as f64) * base_scale_x).floor() as u32;
                let sy = ((cy as f64) * base_scale_y).floor() as u32;
                Some(NationSpawn {
                    name: n.name.clone(),
                    x: sx.min(dims.width.saturating_sub(1)),
                    y: sy.min(dims.height.saturating_sub(1)),
                    strength: n.strength,
                })
            })
            .collect();

        let mut map = Self::from_raw(
            manifest.name.clone(),
            dims.width,
            dims.height,
            ref_w,
            ref_h,
            raw,
            nations,
        );
        map.is_compact_scale = is_compact;

        if let Some(m) = max_dim {
            if map.width > m || map.height > m {
                map = map.downsample_to(m);
            }
        }

        Ok(map)
    }

    pub fn from_raw(
        name: String,
        width: u32,
        height: u32,
        ref_width: u32,
        ref_height: u32,
        terrain_bytes: Vec<u8>,
        nations: Vec<NationSpawn>,
    ) -> Self {
        let mut land_tiles = Vec::new();
        let mut shore_tiles = Vec::new();
        let len = (width as usize) * (height as usize);
        let mut water_comp = vec![0u16; len];

        for i in 0..len {
            let b = terrain_bytes[i];
            if (b & IS_LAND_BIT) != 0 && (b & MAGNITUDE_MASK) != IMPASSABLE_MAGNITUDE {
                land_tiles.push(i as TileRef);
                if (b & SHORELINE_BIT) != 0 {
                    shore_tiles.push(i as TileRef);
                }
            }
        }

        // Compute water connected components via 4-way BFS
        let mut next_comp: u16 = 1;
        let mut q = VecDeque::new();
        let w = width as usize;
        let h = height as usize;
        for start in 0..len {
            if (terrain_bytes[start] & IS_LAND_BIT) == 0 && water_comp[start] == 0 {
                let cid = next_comp;
                next_comp = next_comp.saturating_add(1).max(1);
                water_comp[start] = cid;
                q.push_back(start);
                while let Some(u) = q.pop_front() {
                    let ux = u % w;
                    let uy = u / w;
                    let nbrs = [
                        if ux > 0 { Some(u - 1) } else { None },
                        if ux + 1 < w { Some(u + 1) } else { None },
                        if uy > 0 { Some(u - w) } else { None },
                        if uy + 1 < h { Some(u + w) } else { None },
                    ];
                    for n in nbrs.into_iter().flatten() {
                        if (terrain_bytes[n] & IS_LAND_BIT) == 0 && water_comp[n] == 0 {
                            water_comp[n] = cid;
                            q.push_back(n);
                        }
                    }
                }
            }
        }

        let linear_scale = ((width as f64 / ref_width as f64) * (height as f64 / ref_height as f64)).sqrt();
        let area_scale = linear_scale * linear_scale;
        let num_land_tiles = land_tiles.len() as u32;

        Self {
            name,
            width,
            height,
            ref_width,
            ref_height,
            linear_scale,
            area_scale,
            is_compact_scale: false,
            terrain_bytes,
            num_land_tiles,
            water_comp,
            land_tiles,
            shore_tiles,
            nations,
        }
    }

    /// Downsample cleanly so `max(width, height) <= max_dim`, preserving coastlines, terrain mix,
    /// ocean bit, and scale factor relative to `ref_width x ref_height`.
    pub fn downsample_to(&self, max_dim: u32) -> Self {
        let cur_max = self.width.max(self.height);
        if cur_max <= max_dim {
            return self.clone();
        }
        let ratio = (max_dim as f64) / (cur_max as f64);
        let nw = ((self.width as f64) * ratio).round().max(16.0) as u32;
        let nh = ((self.height as f64) * ratio).round().max(16.0) as u32;
        let mut bytes = vec![0u8; (nw as usize) * (nh as usize)];

        let sx = (self.width as f64) / (nw as f64);
        let sy = (self.height as f64) / (nh as f64);

        for y in 0..nh {
            let y0 = ((y as f64) * sy).floor() as u32;
            let y1 = (((y + 1) as f64) * sy).ceil().min(self.height as f64) as u32;
            for x in 0..nw {
                let x0 = ((x as f64) * sx).floor() as u32;
                let x1 = (((x + 1) as f64) * sx).ceil().min(self.width as f64) as u32;
                let mut land_cnt = 0u32;
                let mut total_cnt = 0u32;
                let mut mag_sum = 0u32;
                let mut ocean_cnt = 0u32;
                let mut impassable_cnt = 0u32;
                for oy in y0..y1.max(y0 + 1) {
                    for ox in x0..x1.max(x0 + 1) {
                        let b = self.terrain_bytes[(oy * self.width + ox) as usize];
                        total_cnt += 1;
                        if (b & IS_LAND_BIT) != 0 {
                            let m = b & MAGNITUDE_MASK;
                            if m == IMPASSABLE_MAGNITUDE {
                                impassable_cnt += 1;
                            } else {
                                land_cnt += 1;
                                mag_sum += m as u32;
                            }
                        } else if (b & OCEAN_BIT) != 0 {
                            ocean_cnt += 1;
                        }
                    }
                }
                let idx = (y * nw + x) as usize;
                if impassable_cnt * 2 > total_cnt {
                    bytes[idx] = IS_LAND_BIT | IMPASSABLE_MAGNITUDE;
                } else if land_cnt * 2 >= total_cnt && land_cnt > 0 {
                    let avg_mag = ((mag_sum / land_cnt) as u8).min(30);
                    bytes[idx] = IS_LAND_BIT | avg_mag;
                } else {
                    bytes[idx] = if ocean_cnt > 0 { OCEAN_BIT } else { 0 };
                }
            }
        }

        // Recompute shoreline bit accurately (4-connected land <-> water adjacency)
        derive_shorelines_and_ocean(&mut bytes, nw, nh);

        let nations = self
            .nations
            .iter()
            .map(|n| NationSpawn {
                name: n.name.clone(),
                x: (((n.x as f64) / (self.width as f64)) * (nw as f64))
                    .floor()
                    .clamp(0.0, (nw - 1) as f64) as u32,
                y: (((n.y as f64) / (self.height as f64)) * (nh as f64))
                    .floor()
                    .clamp(0.0, (nh - 1) as f64) as u32,
                strength: n.strength,
            })
            .collect();

        let mut ds = Self::from_raw(
            format!("{}_{}x{}", self.name, nw, nh),
            nw,
            nh,
            self.ref_width,
            self.ref_height,
            bytes,
            nations,
        );
        ds.is_compact_scale = self.is_compact_scale;
        ds
    }

    /// Generate a diverse procedural training map (continents, seas, mountain ridges, bays)
    /// scaled as if it were a full `2000x1000` reference map so RL generalizes across unseen geometries!
    pub fn generate_procedural(width: u32, height: u32, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let w = width as usize;
        let h = height as usize;
        let mut elev = vec![0.0f64; w * h];

        // Multi-blob continent + mountain ridge generator
        let num_blobs = rng.gen_range(5..=10);
        let blobs: Vec<(f64, f64, f64, f64)> = (0..num_blobs)
            .map(|_| {
                (
                    rng.gen_range(0.12..0.88) * (width as f64),
                    rng.gen_range(0.12..0.88) * (height as f64),
                    rng.gen_range(0.12..0.28) * (width.min(height) as f64),
                    rng.gen_range(0.7..1.4),
                )
            })
            .collect();

        let sea_carves = rng.gen_range(1..=4);
        let seas: Vec<(f64, f64, f64)> = (0..sea_carves)
            .map(|_| {
                (
                    rng.gen_range(0.2..0.8) * (width as f64),
                    rng.gen_range(0.2..0.8) * (height as f64),
                    rng.gen_range(0.08..0.18) * (width.min(height) as f64),
                )
            })
            .collect();

        let p1: f64 = rng.gen_range(0.0..6.28);
        let p2: f64 = rng.gen_range(0.0..6.28);
        let f1: f64 = rng.gen_range(4.0..9.0);
        let f2: f64 = rng.gen_range(7.0..14.0);

        for y in 0..h {
            for x in 0..w {
                let fx = x as f64;
                let fy = y as f64;
                let mut v = 0.0;
                for &(bx, by, r, amp) in &blobs {
                    let dx = fx - bx;
                    let dy = fy - by;
                    let d2 = (dx * dx + dy * dy) / (r * r);
                    v += amp * (-0.5 * d2).exp();
                }
                for &(sx, sy, r) in &seas {
                    let dx = fx - sx;
                    let dy = fy - sy;
                    let d2 = (dx * dx + dy * dy) / (r * r);
                    v -= 1.1 * (-0.7 * d2).exp();
                }
                // Deterministic gentle coastal & mountain noise
                let nx = fx / (width as f64);
                let ny = fy / (height as f64);
                v += 0.14 * (nx * f1 + p1).sin() * (ny * f1 + p2).cos();
                v += 0.08 * (nx * f2 - ny * f2 + p1).cos();
                // Soft ocean border margin
                let ex = (nx.min(1.0 - nx) * 14.0).min(1.0);
                let ey = (ny.min(1.0 - ny) * 14.0).min(1.0);
                v *= ex * ey;
                elev[y * w + x] = v;
            }
        }

        // Choose sea level so ~55-68% of map is land
        let mut sorted = elev.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let land_frac = rng.gen_range(0.52..0.68);
        let sea_level = sorted[((1.0 - land_frac) * (sorted.len() as f64)) as usize];
        let max_elev = sorted[sorted.len() - 1].max(sea_level + 0.01);

        let mut bytes = vec![0u8; w * h];
        for i in 0..(w * h) {
            if elev[i] >= sea_level {
                let norm = ((elev[i] - sea_level) / (max_elev - sea_level)).clamp(0.0, 1.0);
                // ~60% plains (0..9), ~25% highland (10..19), ~15% mountain (20..29)
                let mag = if norm < 0.58 {
                    ((norm / 0.58) * 9.0) as u8
                } else if norm < 0.84 {
                    10 + (((norm - 0.58) / 0.26) * 9.0) as u8
                } else {
                    20 + (((norm - 0.84) / 0.16) * 9.0) as u8
                };
                bytes[i] = IS_LAND_BIT | mag.min(29);
            } else {
                bytes[i] = 0;
            }
        }

        derive_shorelines_and_ocean(&mut bytes, width, height);

        // Reference size 2000 x (2000 * h / w) so scale-invariant physics match standard maps
        let ref_w = 2000u32;
        let ref_h = ((2000.0 * (height as f64) / (width as f64)).round() as u32).max(500);
        Self::from_raw(
            format!("proc_{}", seed),
            width,
            height,
            ref_w,
            ref_h,
            bytes,
            Vec::new(),
        )
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.terrain_bytes.len()
    }

    #[inline]
    pub fn tile_ref(&self, x: u32, y: u32) -> TileRef {
        y * self.width + x
    }

    #[inline]
    pub fn coords(&self, tile: TileRef) -> (u32, u32) {
        (tile % self.width, tile / self.width)
    }

    #[inline]
    pub fn is_valid(&self, tile: TileRef) -> bool {
        (tile as usize) < self.terrain_bytes.len()
    }

    #[inline]
    pub fn is_land(&self, tile: TileRef) -> bool {
        let b = self.terrain_bytes[tile as usize];
        (b & IS_LAND_BIT) != 0 && (b & MAGNITUDE_MASK) != IMPASSABLE_MAGNITUDE
    }

    #[inline]
    pub fn is_water(&self, tile: TileRef) -> bool {
        (self.terrain_bytes[tile as usize] & IS_LAND_BIT) == 0
    }

    #[inline]
    pub fn is_ocean(&self, tile: TileRef) -> bool {
        let b = self.terrain_bytes[tile as usize];
        (b & IS_LAND_BIT) == 0 && (b & OCEAN_BIT) != 0
    }

    #[inline]
    pub fn is_shore(&self, tile: TileRef) -> bool {
        let b = self.terrain_bytes[tile as usize];
        (b & IS_LAND_BIT) != 0 && (b & SHORELINE_BIT) != 0 && (b & MAGNITUDE_MASK) != IMPASSABLE_MAGNITUDE
    }

    #[inline]
    pub fn is_ocean_shore(&self, tile: TileRef) -> bool {
        if !self.is_shore(tile) {
            return false;
        }
        let mut buf = [0u32; 4];
        let n = self.neighbors4(tile, &mut buf);
        for &nb in &buf[..n] {
            if self.is_ocean(nb) {
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn is_edge(&self, tile: TileRef) -> bool {
        let (x, y) = self.coords(tile);
        x == 0 || y == 0 || x + 1 == self.width || y + 1 == self.height
    }

    #[inline]
    pub fn terrain_type(&self, tile: TileRef) -> TerrainType {
        let b = self.terrain_bytes[tile as usize];
        if (b & IS_LAND_BIT) != 0 {
            let mag = b & MAGNITUDE_MASK;
            if mag == IMPASSABLE_MAGNITUDE {
                TerrainType::Impassable
            } else if mag < 10 {
                TerrainType::Plains
            } else if mag < 20 {
                TerrainType::Highland
            } else {
                TerrainType::Mountain
            }
        } else if (b & OCEAN_BIT) != 0 {
            TerrainType::Ocean
        } else {
            TerrainType::Lake
        }
    }

    #[inline]
    pub fn neighbors4(&self, tile: TileRef, out: &mut [TileRef; 4]) -> usize {
        let x = tile % self.width;
        let y = tile / self.width;
        let mut n = 0;
        if x > 0 {
            out[n] = tile - 1;
            n += 1;
        }
        if x + 1 < self.width {
            out[n] = tile + 1;
            n += 1;
        }
        if y > 0 {
            out[n] = tile - self.width;
            n += 1;
        }
        if y + 1 < self.height {
            out[n] = tile + self.width;
            n += 1;
        }
        n
    }

    #[inline]
    pub fn dist_sq(&self, a: TileRef, b: TileRef) -> i64 {
        let (ax, ay) = self.coords(a);
        let (bx, by) = self.coords(b);
        let dx = ax as i64 - bx as i64;
        let dy = ay as i64 - by as i64;
        dx * dx + dy * dy
    }

    #[inline]
    pub fn manhattan_dist(&self, a: TileRef, b: TileRef) -> u32 {
        let (ax, ay) = self.coords(a);
        let (bx, by) = self.coords(b);
        ax.abs_diff(bx) + ay.abs_diff(by)
    }

    /// Adjacent water component ID for a shore land tile (0 if inland)
    pub fn adjacent_water_comp(&self, tile: TileRef) -> u16 {
        let mut buf = [0u32; 4];
        let n = self.neighbors4(tile, &mut buf);
        for &nb in &buf[..n] {
            let c = self.water_comp[nb as usize];
            if c != 0 {
                return c;
            }
        }
        0
    }

    /// All unique non-zero adjacent water component IDs for a shore tile (handles narrow isthmuses cleanly!).
    pub fn adjacent_water_comps(&self, tile: TileRef) -> ([u16; 4], usize) {
        let mut buf = [0u32; 4];
        let n = self.neighbors4(tile, &mut buf);
        let mut comps = [0u16; 4];
        let mut count = 0usize;
        for &nb in &buf[..n] {
            let c = self.water_comp[nb as usize];
            if c != 0 && !comps[..count].contains(&c) {
                comps[count] = c;
                count += 1;
            }
        }
        (comps, count)
    }

    /// Returns true if `tile` (land or water) touches or sits on water component `comp`.
    pub fn has_water_comp(&self, tile: TileRef, comp: u16) -> bool {
        if comp == 0 || !self.is_valid(tile) {
            return false;
        }
        if self.water_comp[tile as usize] == comp {
            return true;
        }
        let (comps, cnt) = self.adjacent_water_comps(tile);
        comps[..cnt].contains(&comp)
    }

    /// Find an open WATER tile (`is_water(t)`) on the same water component as `port_tile`
    /// for spawning/patrolling a Warship (required by OpenFrontIO `PlayerImpl.warshipSpawn`!).
    pub fn find_warship_patrol_water_tile(&self, port_tile: TileRef, preferred_dist: i32) -> Option<TileRef> {
        let (p_comps, p_cnt) = self.adjacent_water_comps(port_tile);
        if p_cnt == 0 {
            return None;
        }
        let (px, py) = self.coords(port_tile);
        let target_d = preferred_dist.max(1);

        // Search outward rings around preferred_dist first so the warship patrols offshore,
        // then fall back to immediately adjacent water tiles.
        let mut best: Option<(i32, TileRef)> = None;
        let max_r = (target_d + 6).min(24);
        let step = if max_r > 12 { 2 } else { 1 };
        for dy in (-max_r..=max_r).step_by(step) {
            let ny = py as i32 + dy;
            if ny < 0 || ny >= self.height as i32 {
                continue;
            }
            for dx in (-max_r..=max_r).step_by(step) {
                let nx = px as i32 + dx;
                if nx < 0 || nx >= self.width as i32 {
                    continue;
                }
                let tr = self.tile_ref(nx as u32, ny as u32);
                if !self.is_water(tr) {
                    continue;
                }
                let wc = self.water_comp[tr as usize];
                if !p_comps[..p_cnt].contains(&wc) {
                    continue;
                }
                let manh = dx.abs() + dy.abs();
                let err = (manh - target_d).abs();
                if best.map_or(true, |(be, _)| err < be) {
                    best = Some((err, tr));
                }
            }
        }
        if let Some((_, wt)) = best {
            return Some(wt);
        }

        let mut buf = [0u32; 4];
        let n = self.neighbors4(port_tile, &mut buf);
        for &nb in &buf[..n] {
            if self.is_water(nb) {
                return Some(nb);
            }
        }
        None
    }

    /// Scale a full-map linear distance (e.g., defensePostRange=30) into this map's coordinates.
    #[inline]
    pub fn scaled_radius(&self, full_radius: f64) -> f64 {
        (full_radius * self.linear_scale).max(1.5)
    }

    /// Convert a distance in this map's coordinates to virtual full-map distance.
    #[inline]
    pub fn to_virtual_dist(&self, map_dist: f64) -> f64 {
        map_dist / self.linear_scale
    }
}

fn derive_shorelines_and_ocean(bytes: &mut [u8], width: u32, height: u32) {
    let w = width as usize;
    let h = height as usize;
    let len = w * h;

    // Clear ocean & shoreline bits first
    for b in bytes.iter_mut() {
        *b &= !(SHORELINE_BIT | OCEAN_BIT);
    }

    // Find largest connected water body -> mark as OCEAN_BIT
    let mut visited = vec![false; len];
    let mut best_comp: Vec<usize> = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..len {
        if (bytes[start] & IS_LAND_BIT) == 0 && !visited[start] {
            let mut comp = Vec::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                comp.push(u);
                let ux = u % w;
                let uy = u / w;
                if ux > 0 && !visited[u - 1] && (bytes[u - 1] & IS_LAND_BIT) == 0 {
                    visited[u - 1] = true;
                    q.push_back(u - 1);
                }
                if ux + 1 < w && !visited[u + 1] && (bytes[u + 1] & IS_LAND_BIT) == 0 {
                    visited[u + 1] = true;
                    q.push_back(u + 1);
                }
                if uy > 0 && !visited[u - w] && (bytes[u - w] & IS_LAND_BIT) == 0 {
                    visited[u - w] = true;
                    q.push_back(u - w);
                }
                if uy + 1 < h && !visited[u + w] && (bytes[u + w] & IS_LAND_BIT) == 0 {
                    visited[u + w] = true;
                    q.push_back(u + w);
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
    }
    for idx in best_comp {
        bytes[idx] |= OCEAN_BIT;
    }

    // Mark shoreline bits
    let mut is_shore_flag = vec![false; len];
    for i in 0..len {
        let is_land = (bytes[i] & IS_LAND_BIT) != 0;
        let is_imp = is_land && (bytes[i] & MAGNITUDE_MASK) == IMPASSABLE_MAGNITUDE;
        if is_imp {
            continue;
        }
        let ux = i % w;
        let uy = i / w;
        let nbrs = [
            if ux > 0 { Some(i - 1) } else { None },
            if ux + 1 < w { Some(i + 1) } else { None },
            if uy > 0 { Some(i - w) } else { None },
            if uy + 1 < h { Some(i + w) } else { None },
        ];
        for n in nbrs.into_iter().flatten() {
            let n_land = (bytes[n] & IS_LAND_BIT) != 0;
            let n_imp = n_land && (bytes[n] & MAGNITUDE_MASK) == IMPASSABLE_MAGNITUDE;
            if is_land && !n_land {
                is_shore_flag[i] = true;
                break;
            } else if !is_land && n_land && !n_imp {
                is_shore_flag[i] = true;
                break;
            }
        }
    }
    for i in 0..len {
        if is_shore_flag[i] {
            bytes[i] |= SHORELINE_BIT;
        }
    }
}
