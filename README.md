# Oscar-AI (`front-ai`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gusahlg/oscar-ai/blob/main/notebooks/front_ai_colab.ipynb)

A high-performance, pure-Rust headless simulator, reinforcement-learning training pipeline, and live private-lobby multiplayer AI for **OpenFrontIO** tuned to **FrontWars.io** mechanics.

> **Licensed under `MIT OR Apache-2.0`** (see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE)).

---

## Highlights

- **Exact Mechanical Parity Headless Rust Simulator (`crates/front-sim`)**:
  - Verified side-by-side across **44 automated TypeScript ↔ Rust parity checks** (`parity/verify_ts_rust_parity.ts`) against OpenFrontIO's canonical `@openfront/engine` and FrontWars's `DefaultConfig.ts` to 6 decimal places (map loader, `maxTroops`, `troopIncreaseRate` + overcap decay, `goldAdditionRate`, `attackLogic` on Plains/Mountain/DefensePost/Fallout, Port/Factory cost pools, MIRV cost scaling, SAM range & 45-tick dynamic upgrade ramp, `trainSaturation`, FrontWars flat Factory vs `(level+1)` City/Port train gold, iterative exponential nuke troop decay, fallout clearing on reconquest, structure capture on conquest, enclave encirclement annexation, water-only Warship patrol/retreat/healing, and realistic diplomacy).
  - Supports both **`frontwars`** (`72%` win threshold, separate Port/Factory pools, flat `35M` MIRV, `70`-tile SAMs, FrontWars `attackLogic` & train gold) and **`openfront`** (`80%` win threshold, v35+ `attackLogic`, shared Port+Factory pool, `trainSaturation`, `70–102` dynamic SAM range, escalating `25M + 15M*k` MIRV).
- **Hybrid Pure-Rust Neural AI (`crates/front-ai-core`)** — zero Python/PyTorch runtime dependencies at play time:
  - **`StartLocationNet v6`** (`weights/start_net.fwai`, 730 KB): Dual-stream spatial ResNet (`9×32×32`) + 16-feature high-resolution candidate scorer featuring **connected-landmass component labeling**, **same-landmass Voronoi open-territory share**, `r=75` open-Plains corridor scoring, and mainland sanity filtering.
  - **Three Scalable `StrategyNet` Brains (`FWAI v2` Per-Row Symmetric INT8 AVX2+FMA & FP32)**:
    - **`v7-Titan` (`weights/strategy_net_v7t.fwai`, 81.2M total / 57.6M actor -> 58 MB INT8, ~11.5 ms CPU)**: 6-layer `d=384` Entity Relational Transformer + 2-layer Spatial Cross-Attention + 8-layer `d=1024` Residual Actor Trunk + risk-conditioned ratio head + player-ID temporal combat/momentum memory & post-commitment reserve margins.
    - **`v7-Fast` (`weights/strategy_net_v7m.fwai` & default `weights/strategy_net.fwai`, 15.4M total / 10.1M actor -> 11.5 MB INT8, ~3.5 ms CPU)**: 4-layer `d=256` Entity Transformer + 4-layer `d=512` Actor Trunk — laptop-friendly latency with flagship real-engine performance.
    - **`v6` (`weights/strategy_net_v6.fwai` & `strategy_net_openfront_v6.fwai`, 2.66M FP32 -> 11 MB, ~1.6 ms CPU)**: Lightweight 2-layer Transformer baseline for ultra-low-end hardware and 3-point scaling comparisons.
  - **AlphaStar-Style Per-Head `min_p` + Temperature Sampling** (`mil=0.65, ratio=0.0, econ=0.85, spc=0.85, min_p=0.025`, `--greedy` override): Eliminates high-frequency `argmax` collapse onto `Hold`/`SaveGold`, unlocking full Factory/SAM/Silo/Nuke rates and `+16%–21%` higher win rates without risky blunders.
  - **Tactical Executor**: Translates high-level policy decisions into exact coordinates — Rail-Hub clustered Cities/Ports/Factories inside SAM umbrellas, dedicated `BuildNewSAM` vs cluster-protecting `UpgradeSAM`, exact water-component-filtered amphibious naval landings, live incoming-nuke radar (`g[67]`), and SAM-cooldown-aware nuclear targeting.
- **Multi-GPU RL Training (`training/`, `notebooks/front_ai_colab.ipynb`)**:
  - Trained across **43 diverse maps** via teacher/v6 distillation + decoupled critic & auxiliary survival-head warmup + double-buffered async long-horizon masked PPO (`γ=0.9997`, `λ=0.992`, `dt=4`, BF16/TF32) + **Punisher/Counter-Puncher Friends**, Crowded Hard/Impossible Nations, Buffed Experts, and League Self-Play on Google Colab L4 GPUs.
- **One-Command Zero-Domain Private-Lobby Multiplayer & Remote SSH Offloading (`crates/front-live-client`, `server/`)**:
  - `./server/play.sh` boots a clean, ad-free, offline-first self-hosted multiplayer cluster with **lockstep-verified FrontWars.io rules** (`72%` win, separate Port/Factory pools, flat `35M` MIRV, `70`-tile SAMs), exposes everything over one single port (`server/gateway.ts`), opens an instant free **Cloudflare Quick Tunnel HTTPS URL**, and injects a collapsible **🤖 Oscar-AI** corner pill inside the browser.
  - **Mix Any Models in the Same Lobby**: Pick `Auto (Best)`, `v7-Titan (80M)`, `v7-Fast (15M)`, or `v6 (2.66M)` per bot — or click **`+1 Each`** to drop one of each size into the same game!
  - **Remote SSH Compute Offloading (`OSCAR_SSH_HOSTS` / `--ssh-host`)**: Automatically detects SSH compute hosts (e.g., `louise-pc`) with a built `front-live-client` binary and lets you run heavy `v7-Titan` brains remotely over SSH from the browser widget (`Run Brain On: Local CPU | louise-pc (SSH)`).
  - Verified end-to-end by `server/test_gateway_e2e.ts`, `server/run_e2e_test.ts`, `server/bench_real_engine.ts` (`0` engine warnings across 200+ real `@openfront/engine` games), and `server/bench_arena.ts` (multi-model head-to-head arena).

---

## Verified Real `@openfront/engine` Scaling Curve (40 Games Each, Zero Warnings)

Evaluated directly inside the live `@openfront/engine` via `server/bench_real_engine.ts --suite full --strict` across **40 real games per model** (20 diverse maps/difficulties × 2 seeds: 4 Easy, 5 Medium, 7 Hard, 4 Impossible; exact live `server/live_bridge.ts` + pure-Rust `front-live-client ipc-brain` pipeline, **0 OscarAI warnings across all games**):

| Model | Params / Disk | Wins (/40) | Conquests | Alive (/40) | Avg Land | Avg Rank | Fac / SAM / Silo / Nuke | Pure-CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v6`** (`strategy_net_v6.fwai`) | 2.66M / 11 MB | 16 / 40 (40.0%) | 5 | 30 / 40 (75.0%) | 22.40% | 12.45 | 74 / 10 / 2 / 66 | **1.64 ms** |
| **`v7-Fast`** (`strategy_net_v7m.fwai`) | 15.4M / 11 MB INT8 | **18 / 40 (45.0%)** | **6** | **32 / 40 (80.0%)** | **24.40%** | 11.73 | **76** / 8 / **7** / 84 | **3.68 ms** |
| **`v7-Titan`** (`strategy_net_v7t.fwai`) | 81.2M / 58 MB INT8 | 17 / 40 (42.5%) | 5 | 31 / 40 (77.5%) | 23.65% | **10.75** | 70 / **10** / 2 / **86** | 11.51 ms |

- **`v7-Fast` (`15.4M INT8`)** beats `v6` across every metric (`+5%` wins, `+2.0%` avg land, `3.5×` more Silos, `+27%` more Nukes, `80%` survival including a Hard win on Australia and 9/9 Easy+Medium sweep) at just `3.68 ms` CPU!
- **`v7-Titan` (`81.2M INT8`)** delivers the strongest Hard-lobby survival and strategic placement (`avgRank = 10.75`, including a single-digit `9.80` seed-2 run and `#1` overall in 6-AI head-to-head real-engine arenas at `+3.1` ranks and `+37%` land over `v6`).

---

## Headless Rust Simulator Benchmarks (v4 Historical Reference, Zero-Leakage Splits)

Maps are strictly split with zero leakage:
- **Train (14)**: `world`, `pangaea`, `northamerica`, `southamerica`, `asia`, `australia`, `mars`, `blacksea`, `mena`, `iceland`, `baikal`, `eastasia`, `between_two_seas`, `giant_world_map`
- **Validation (3, checkpoint selection only)**: `europe`, `britannia`, `africa`
- **Untouched Test (4, never trained on)**: `italia`, `balkans`, `china`, `canada`
- **Strictly Locked New4 (4, never seen during training or tuning)**: `france`, `japan`, `scandinavia`, `indiansubcontinent`

Evaluated via `training/eval_benchmark.py --games 120 --max-dim 140 --max-ticks 6500` (120 games per suite = **1,920 total games**, 10 background bots, realistic anti-cheese diplomacy where 1v1 alliances are always rejected):

| Suite | Maps | Ruleset | Opponents | Wins | Win Rate (95% Wilson CI) | Avg Place | Avg SAMs |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1v1 vs Experts** | Untouched Test | FrontWars | Expert (0 alliances) | 115 / 120 | **95.8%** `[90.6%, 98.2%]` | **1.04** | 0.58 |
| **Val Maps (6p FFA)** | Validation (3) | FrontWars | All 5 Experts | 115 / 120 | **95.8%** `[90.6%, 98.2%]` | **1.05** | 1.80 |
| **6p FFA vs All 5 Experts** | **Locked New4** | FrontWars | All 5 Experts | 113 / 120 | **94.2%** `[88.4%, 97.1%]` | **1.07** | 1.80 |
| **4p FFA vs Experts** | Untouched Test | FrontWars | 3 Experts | 112 / 120 | **93.3%** `[87.4%, 96.6%]` | **1.09** | 1.38 |
| **Higher-Res 220 (6p FFA)** | Untouched Test | FrontWars | All 5 Experts | 111 / 120 | **92.5%** `[86.4%, 96.0%]` | **1.12** | 1.38 |
| **6p FFA vs All 5 Experts** | Untouched Test | FrontWars | All 5 Experts | 109 / 120 | **90.8%** `[84.3%, 94.8%]` | **1.14** | 1.64 |
| **1v1 vs GoodHuman** | Untouched Test | FrontWars | GoodHuman | 108 / 120 | **90.0%** `[83.3%, 94.2%]` | **1.10** | 0.48 |
| **Seen Maps (6p FFA)** | Seen (4) | FrontWars | All 5 Experts | 101 / 120 | **84.2%** `[76.6%, 89.6%]` | **1.20** | 2.38 |
| **4p FFA vs GoodHumans** | Untouched Test | FrontWars | 3 GoodHumans | 99 / 120 | **82.5%** `[74.7%, 88.3%]` | **1.27** | 0.92 |
| **6p FFA vs GoodHumans** | Untouched Test | FrontWars | 5 GoodHumans | 97 / 120 | **80.8%** `[72.9%, 86.9%]` | **1.47** | 1.34 |
| **6p FFA vs GoodHumans** | **Locked New4** | FrontWars | 5 GoodHumans | 94 / 120 | **78.3%** `[70.1%, 84.8%]` | **1.73** | 1.44 |
| **6p FFA vs +15% Buffed** | Untouched Test | FrontWars | All 5 Experts (+15% stats) | 56 / 120 | **46.7%** `[38.0%, 55.6%]` | **1.86** | 1.73 |
| **6p FFA vs +20% Buffed** | Untouched Test | FrontWars | All 5 Experts (+20% stats) | 48 / 120 | **40.0%** `[31.7%, 48.9%]` | **1.97** | 1.27 |
| **4p FFA vs Experts** | Untouched Test | OpenFrontIO | 3 Experts | 102 / 120 | **85.0%** `[77.5%, 90.3%]` | **1.18** | 0.27 |
| **6p FFA vs All 5 Experts** | **Locked New4** | OpenFrontIO | All 5 Experts | 100 / 120 | **83.3%** `[75.7%, 88.9%]` | **1.21** | 0.61 |
| **6p FFA vs All 5 Experts** | Untouched Test | OpenFrontIO | All 5 Experts | 89 / 120 | **74.2%** `[65.7%, 81.2%]` | **1.38** | 0.75 |

> Compared to our initial v3 release, v4 + `StartLocationNet v4` improved untouched 6p FFA vs All 5 Experts from `78.3%` → **`90.8%`** (**`94.2%`** on strictly locked maps), 6p FFA vs GoodHumans from `60.0%` → **`80.8%`**, +15% Buffed Experts from `31.7%` → **`46.7%`**, +20% Buffed Experts from `20.0%` → **`40.0%`** (**2× higher**), and OpenFrontIO 4p FFA vs Experts from `65.0%` → **`85.0%`**.

---

## Play Against Oscar-AI With Friends (Private Lobby Guide)

> **Important Note on Third-Party `frontwars.io`**: Oscar-AI intentionally does **not** bypass Cloudflare Turnstile, anti-bot challenges, or terms of service on the third-party commercial `frontwars.io` service, and does not spoof human browser clients there. Instead, you self-host the open-source OpenFrontIO multiplayer server locally (configured with FrontWars's 72% win threshold and maps), share the browser link with your friends over LAN / Tailscale / Cloudflare Tunnel, create a private lobby, and drop Oscar-AI straight into it with its invite code!

### 1. Prerequisites & Setup

Install Rust (`cargo`), Node.js (`v20+`), and clone the open-source OpenFrontIO server + maps into `vendor/OpenFrontIO`:

```bash
git clone https://github.com/gusahlg/oscar-ai.git
cd oscar-ai

# Clone upstream OpenFrontIO server & map assets
mkdir -p vendor
git clone --depth 1 https://github.com/openfrontio/OpenFrontIO.git vendor/OpenFrontIO
cd vendor/OpenFrontIO && npm ci --ignore-scripts --engine-strict=false && cd ../..

# Build the pure-Rust AI inference client
cargo build --release -p front-live-client
```

### 2. One-Command Zero-Domain Hosting + In-Browser AI (Recommended!)

**Linux / macOS:**
```bash
./server/play.sh
```

**Windows (PowerShell or Command Prompt):**
```powershell
.\server\play.cmd
```
> On Windows, `.\server\play.cmd` (or `.\server\play.ps1`) automatically builds the pure-Rust AI binary, downloads a local portable Node.js runtime into `vendor\node` if official Windows Node.js is not already on `PATH`, bootstraps `vendor\OpenFrontIO`, and boots the server + gateway cleanly (also supports `--local`, `--tailscale`, `--openfront`, and `--port=8080`). Install `cloudflared` (`winget install Cloudflare.cloudflared`) for instant public friend links, or play locally at `http://localhost:8080`.

No domain, no router port-forwarding, no Cloudflare account, and zero installs for your friends! In ~10 seconds, the launcher:
1. Patches `vendor/OpenFrontIO` with an opt-in **FrontWars.io ruleset** (`72%` win threshold, separate Port/Factory cost pools, flat `35M` MIRV, fixed `70`-tile SAMs, `75`-tick SAM/Silo cooldown, `20`-tick Port build, `80`-tile trains) applied lockstep-safely to both server workers and every browser Web Worker.
2. Starts the single-port HTTP+WebSocket gateway (`server/gateway.ts`, port `8080`) and opens an instant public HTTPS link (`https://<random>.trycloudflare.com`) via Cloudflare Quick Tunnel (also supports `--tailscale`, `--local`, and `--openfront`).
3. Adds a collapsible **🤖 Oscar-AI** corner pill directly in the browser:
   - Open the printed link → click **Create Lobby** (fully offline-first, ad-free, lobby code is **auto-detected** automatically!).
   - Choose **AI Brain** (`Auto (Best)`, `v7-Titan (80M)`, `v7-Fast (15M)`, or `v6 (2.66M)`) and **Run Brain On** (`Local CPU` or any auto-detected SSH compute host such as `louise-pc (SSH)` via `OSCAR_SSH_HOSTS`).
   - Click **`+ Add Titan / Fast / v6`**, **`+3 AIs`**, or **`+1 Each`** to mix multiple model sizes in the exact same lobby!
   - Click **📋 Copy Friend Link** and paste it in Discord — your friends click the link and drop straight into your lobby!

### 3. Manual CLI Invite & Remote SSH Compute (Optional)

If you prefer running the server manually (`./server/start_server.sh` on Linux/macOS, or `.\server\start_server.cmd` on Windows) and inviting AIs from a separate terminal:

```bash
# Linux / macOS (default Auto/v7-Fast; pass --strategy-weights or --ssh-host louise-pc to customize)
./server/join_ai.sh <INVITE_CODE> OscarTitan --strategy-weights weights/strategy_net_v7t.fwai --ssh-host louise-pc
```

```powershell
# Windows (PowerShell or Command Prompt)
.\server\join_ai.cmd <INVITE_CODE> OscarAI
```

Need multiple AIs in the same lobby? Run the join command with a second name (`OscarAI-2`) in another terminal, or pass `--host <IP>` / `--ruleset openfront` as needed.

---

## Verification & Test Suites

```bash
# 1. Rust headless simulator & AVX2/INT8 unit tests
cargo test --release --workspace --exclude front-sim-py

# 2. 44-check TypeScript <-> Rust exact formula & map parity suite
cargo build --release -p front-sim --bin front_sim_parity
(cd vendor/OpenFrontIO && ./node_modules/.bin/tsx ../../parity/verify_ts_rust_parity.ts)

# 3. Single-Port Gateway + FrontWars Ruleset + 1-Click AI + Rematch/Multi-AI + SSH Probe E2E Test
cargo build --release -p front-live-client
(cd vendor/OpenFrontIO && ./node_modules/.bin/tsx ../../server/test_gateway_e2e.ts)

# 4. 20-Game Real @openfront/engine Strict Zero-Warning Benchmark & 6-AI Head-to-Head Arena
(cd vendor/OpenFrontIO && ./node_modules/.bin/tsx ../../server/bench_real_engine.ts --suite full --strategy-weights ../../weights/strategy_net_v7t.fwai --strict)
(cd vendor/OpenFrontIO && ./node_modules/.bin/tsx ../../server/bench_arena.ts)

# 5. PyTorch <-> Pure-Rust FP32/INT8 numerical equivalence & vectorized env tests
pytest -v tests/test_equivalence_and_env.py
```

---

## Training Your Own Models (Local CUDA GPU or Google Colab)

### Local GPU Training

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy maturin pytest
maturin develop --release -m crates/front-sim-py/Cargo.toml

# 1. Train StartLocationNet via paired-seed counterfactual rollouts
python -u training/train_start_net.py \
  --ruleset frontwars --scenarios 4500 --val-scenarios 400 --candidates 6 \
  --rollout-ticks 3200 --max-dim 120 --num-humans 0 --epochs 50 --out weights/start_net.fwai

# 2. Train StrategyNet via BC Warm-Start + Long-Horizon Masked PPO + ZPD Buffed Gauntlet + League Self-Play
python -u training/train_ppo.py \
  --ruleset frontwars --updates 900 --rollout-steps 256 --num-envs 64 \
  --max-dim 120 --eval-max-dim 140 --out weights/strategy_net.fwai

# 3. Benchmark across untouched test maps
python -u training/eval_benchmark.py --games 120 --max-dim 140 --max-ticks 6500
```

### Overnight Google Colab Training (T4 / L4 / A100)

Open [`notebooks/front_ai_colab.ipynb`](notebooks/front_ai_colab.ipynb) in Google Colab, mount Google Drive for persistent checkpoints, and run all cells overnight. Download the exported `start_net.fwai` and `strategy_net.fwai` into `weights/`.

---

## Repository Structure

```text
├── crates/
│   ├── front-sim/          # Native Rust OpenFront/FrontWars headless simulator + parity CLI
│   ├── front-ai-core/      # Feature extractors, pure-Rust StartLocationNet & StrategyNet, tactical executor
│   ├── front-sim-py/       # PyO3 + Rayon parallel vectorized RL environment & evaluator
│   └── front-live-client/  # Pure-Rust live inference brain (NDJSON IPC over stdin/stdout)
├── training/               # PyTorch models, StartLocationNet trainer, ZPD PPO trainer, benchmarks
├── server/                 # Live zbin WebSocket private-lobby client, launcher scripts, E2E test harness
├── parity/                 # Side-by-side TypeScript <-> Rust parity verification suite
├── tests/                  # PyTorch <-> pure-Rust numerical equivalence & mask tests
├── notebooks/              # Google Colab overnight GPU training notebook
├── weights/                # Pre-trained pure-Rust weights (start_net.fwai, strategy_net*.fwai)
└── docs/                   # Architecture notes (ARCHITECTURE.md)
```

---

## License

Dual-licensed under either:

- **MIT License** ([`LICENSE-MIT`](LICENSE-MIT))
- **Apache License, Version 2.0 or later** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.
