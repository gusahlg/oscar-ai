# front-ai Architecture & Engineering Plan

## Overview
`front-ai` is an end-to-end Rust + PyTorch RL game AI system for OpenFront / FrontWars-style real-time territorial strategy games.

## Components
1. **`crates/front-sim` (Rust Headless Simulator)**:
   - Loads real OpenFrontIO / FrontWars binary maps (`map.bin`, `map4x.bin`, `map16x.bin`, `mini_map.bin` + `manifest.json`) and supports procedural test maps.
   - Implements BOTH `Ruleset::FrontWars` (72% win threshold preset, FrontWars combat/trade/train/SAM/MIRV formulas) and `Ruleset::OpenFront` (80% win threshold, density-aware combat, shared Port+Factory cost pool, deterministic level-scaling SAMs, escalating MIRV price).
   - Full mechanics: spawn phase (52-tile radius-4 placement, min distance 30), exact troop growth (`(10 + troops^0.73/4)*(1 - troops/max_troops)`), Cities (+250k cap/lvl), Ports + Trade Ships, Factories + Rail + Trains, Defense Posts (5x def / 3x slow in r=30), Warships (patrol/raid/intercept/veterancy), Transport Ships (max 3, amphibious landings), Missile Silos, Atom/Hydrogen/MIRV nukes, SAM Launchers, Alliances & 300-tick Traitor debuff, 20-tick Enclave Encirclement Annexation, and per-player Curriculum Buff multipliers.
   - 5-tier built-in opponent ladder:
     - `Tier 1 (Bot)`: Faithful OpenFront/FrontWars Bot/Tribe AI.
     - `Tier 2 (Nation)`: Ratio-driven Nation AI (cities/ports/factories/SAMs/nukes).
     - `Tier 3 (GoodHuman)`: Optimal 35-45% regen pacing, coastal plains spawn, bot farming, economy scaling, defense posts, nukes.
     - `Tier 4 (ExpertHuman)`: Active bot encirclement, multi-front opportunism (traitor/distracted pouncing), rail/port optimization, warship control, SAM umbrella over core cities, coordinated MIRV+swarm endgame, retreat micro, alliance/betrayal timing.
     - `Tier 5 (BuffedExpert)`: Tier 4 with configurable troop/gold buffs (`+15%..+50%`) + self-play league checkpoints.

2. **`crates/front-ai-core` (Hybrid Rust AI + Pure-Rust NN Inference)**:
   - **StartLocationNet**: Residual 2D ConvNet over `32x32` spatial map features (9 channels: land, plains, highland, mountain, ocean shore, water, periphery, claimed spawns/exclusion, local open land score) -> `32x32` spawn logit map + local exact-tile refiner.
   - **StrategyNet**: Dual-stream neural network combining:
     - `obs_global` (64 floats): self economy, troops vs 42% regen peak, structure counts/costs, rank, win progress, threats.
     - `obs_entities` (12 x 24 floats): top-12 relevant neighbors/leaders/threats (troop ratio, density, shared border, defense posts, encirclement ratio, nuke target value, alliance/traitor status).
     - `obs_map` (8 x 16 x 16 spatial grid): territory, troop density, neutral land, bots, terrain, structures/SAMs, frontlines.
     - Outputs factored action heads: Military action (`Hold`, `ExpandTN`, `Attack(k)`, `Encircle(k)`, `NavalInvade(k)`, `Retreat`), Attack Ratio bucket (`15/25/35/50/70%`), Economy action (`Save`, `City`, `Port`, `Factory`, `DefensePost`, `Silo`, `SAM`, `Warship`), Special action (`None`, `Atom(k)`, `Hydro(k)`, `MIRV(k)`, `Ally(k)`, `Betray(k)`).
   - **Rust Tactical Execution Engine**: Translates strategic decisions into pixel-accurate game actions (encirclement flank selection, optimal safe city/silo placement, rail-maximizing factory placement, greedy set-cover SAM placement, chokepoint defense post placement, unprotected high-value nuke targeting, smart boat launch/retreat micro).
   - Zero-dependency pure-Rust forward pass loading `.fwai` binary weights exported from PyTorch.

3. **`crates/front-sim-py` + `training/` + `notebooks/front_ai_colab.ipynb`**:
   - PyO3 (`abi3-py310`) multi-threaded vectorized environments (`VecFrontEnv`, `StartLocationEnv`) powered by Rayon.
   - GPU training in PyTorch (local RTX 3070 AND turnkey Google Colab notebook with Drive checkpointing):
     - Phase 1: Train `StartLocationNet` via simulated match outcomes across diverse maps.
     - Phase 2: Imitation warm-start (optional) + Multi-head Masked PPO with GAE, curriculum escalation (Tier 1 -> Tier 4 -> Tier 5 Buffed Experts), and Self-Play League snapshots.
   - Benchmark suite evaluating win rates against Good, Expert, and Buffed Expert opponents across multiple maps.

4. **`parity/` (TypeScript vs Rust Parity Verification)**:
   - Runs `@openfront/engine` (from `vendor/OpenFrontIO`) alongside `front-sim` on identical maps/seeds/intents to verify exact formula, growth, combat, cost, enclave, and victory parity.

5. **`server/` + `crates/front-live-client` (Self-Hosted Private-Lobby Server & Invite-Code AI Client)**:
   - Runs the open-source OpenFront/FrontWars server locally (with FrontWars 72% win-threshold preset) where friends join in any browser via private lobby invite code.
   - `front-live-client` connects to any lobby on the self-hosted server using ONLY `--code <INVITE_CODE>`, via a real WebSocket `zbin` + lockstep `@openfront/engine` shadow bridge, runs `StartLocationNet` + `StrategyNet` + Tactical Engine in Rust, and emits real `ClientIntentMessage` frames.
