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
  - **`StartLocationNet`** (`weights/start_net.fwai`, 91 KB): Dual-stream spatial CNN (`9×32×32`) + 16-feature high-resolution candidate scorer featuring **connected-landmass component labeling**, **same-landmass Voronoi open-territory share**, `r=75` open-Plains corridor scoring, and mainland sanity filtering. Trained via 29,400+ paired-seed counterfactual rollouts (`val_top1_adv = +0.550`).
  - **`StrategyNet`** (`weights/strategy_net.fwai` for FrontWars & `weights/strategy_net_openfront.fwai` for OpenFrontIO, 1.5 MB each): Resolution-invariant dual-stream spatial CNN (`8×16×16`) + **permutation-equivariant relational entity-pointer encoder** (`16 × 32`, with mean-context interaction so every rival is evaluated relative to the full lobby) + **decoupled nonlinear critic** + factored masked policy heads (`military`, `ratio`, `economy`, `nuke/diplomacy`). Verified `< 1e-4` numerical equivalence between PyTorch and pure-Rust inference (`tests/test_equivalence_and_env.py`).
  - **Tactical Executor**: Translates high-level policy decisions into exact coordinates — Rail-Hub clustered Cities/Ports/Factories inside SAM umbrellas, automatic structure upgrades when spacing is full, neutral-shore island-hopping boats when landlocked, and SAM-cooldown-aware nuclear targeting.
- **Hardcore Overnight GPU Training (`training/`, `notebooks/front_ai_colab.ipynb`)**:
  - Trained over **35+ million decisions** via BC warm-start + decoupled critic warmup + long-horizon masked PPO (`γ=0.9995`, `λ=0.985`, `rollout=256`) + **Adaptive Zone-of-Proximal-Development (ZPD) Buffed Opponent Gauntlet** (per-episode buffs sampled up to `+38%` across troop growth, gold, max troops, attack efficiency, and starting gold + shuffled All-5 Expert archetypes + non-allying Atom-Bomb-spamming GoodHumans + League Self-Play).
  - Includes a turnkey **Google Colab notebook** ([`notebooks/front_ai_colab.ipynb`](notebooks/front_ai_colab.ipynb)) for T4/L4/A100 overnight training with Google Drive checkpointing.
- **Verifiably Working Live Private-Lobby Multiplayer (`crates/front-live-client`, `server/`)**:
  - Joins any private lobby on the self-hosted FrontWars/OpenFront server using **only an invite code** (`./server/join_ai.sh <INVITE_CODE>`) over the real binary `zbin` WebSocket protocol, maintaining canonical lockstep state via `@openfront/engine` and driving pure-Rust inference over NDJSON IPC.
  - Verified end-to-end by `server/run_e2e_test.ts` (real private lobby creation → invite-code join → `lobby_info` check → FrontWars `72%` config → `StartLocationNet` spawn → sustained on-wire combat/diplomacy intents with zero errors and zero engine warnings).

---

## Verified Benchmark Results (Pure-Rust Inference, Zero-Leakage Splits)

Maps are strictly split with zero leakage:
- **Train (8)**: `world`, `pangaea`, `northamerica`, `southamerica`, `asia`, `australia`, `mars`, `blacksea`
- **Validation (3, checkpoint selection only)**: `europe`, `britannia`, `africa`
- **Untouched Final Test (4, never seen during training)**: `italia`, `balkans`, `china`, `canada`

Evaluated via `training/eval_benchmark.py --games 120 --max-dim 140 --max-ticks 6500` (120 games per suite, 10 background bots, realistic anti-cheese diplomacy where 1v1 alliances are always rejected):

| Suite | Maps | Ruleset | Opponents | Wins | Win Rate (95% Wilson CI) | Avg Place |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **1v1 vs Experts** | Untouched Test | FrontWars | Expert (0 alliances) | 116 / 120 | **96.7%** `[91.7%, 98.7%]` | **1.03** |
| **Higher-Res 220 (6p FFA)** | Untouched (`italia`/`balkans`) | FrontWars | All 5 Experts | 112 / 120 | **93.3%** `[87.4%, 96.6%]` | **1.10** |
| **4p FFA vs Experts** | Untouched Test | FrontWars | 3 Experts | 108 / 120 | **90.0%** `[83.3%, 94.2%]` | **1.12** |
| **1v1 vs GoodHuman** | Untouched Test | FrontWars | GoodHuman | 107 / 120 | **89.2%** `[82.3%, 93.6%]` | **1.11** |
| **Val Maps (6p FFA)** | Validation (3) | FrontWars | All 5 Experts | 107 / 120 | **89.2%** `[82.3%, 93.6%]` | **1.16** |
| **Seen Maps (6p FFA)** | Seen (4) | FrontWars | All 5 Experts | 103 / 120 | **85.8%** `[78.5%, 91.0%]` | **1.17** |
| **6p FFA vs All 5 Experts** | Untouched Test | FrontWars | All 5 Experts | 94 / 120 | **78.3%** `[70.1%, 84.8%]` | **1.42** |
| **4p FFA vs GoodHumans** | Untouched Test | FrontWars | 3 GoodHumans | 79 / 120 | **65.8%** `[57.0%, 73.7%]` | **1.53** |
| **6p FFA vs GoodHumans** | Untouched Test | FrontWars | 5 GoodHumans | 72 / 120 | **60.0%** `[51.1%, 68.3%]` | **1.85** |
| **6p FFA vs +15% Buffed** | Untouched Test | FrontWars | All 5 Experts (+15% stats) | 38 / 120 | **31.7%** `[24.0%, 40.4%]` | **2.21** |
| **6p FFA vs +20% Buffed** | Untouched Test | FrontWars | All 5 Experts (+20% stats) | 24 / 120 | **20.0%** `[13.8%, 28.0%]` | **2.49** |
| **6p FFA vs All 5 Experts** | Untouched Test | OpenFrontIO | All 5 Experts | 83 / 120 | **69.2%** `[60.4%, 76.7%]` | **1.48** |
| **4p FFA vs Experts** | Untouched Test | OpenFrontIO | 3 Experts | 78 / 120 | **65.0%** `[56.1%, 72.9%]` | **1.38** |

> On held-out validation maps (`europe`, `britannia`, `africa`), the same converged checkpoint scores **100.0% (60/60)** in 1v1 vs Experts, **98.3% (59/60)** in 4p FFA vs Experts, and **96.7% (58/60)** in 1v1 vs GoodHuman.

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

```bash
./server/play.sh
```

No domain, no router port-forwarding, no Cloudflare account, and zero installs for your friends! In ~10 seconds, `./server/play.sh`:
1. Patches `vendor/OpenFrontIO` with an opt-in **FrontWars.io ruleset** (`72%` win threshold, separate Port/Factory cost pools, flat `35M` MIRV, fixed `70`-tile SAMs, `75`-tick SAM/Silo cooldown, `20`-tick Port build, `80`-tile trains) applied lockstep-safely to both server workers and every browser Web Worker.
2. Starts the single-port HTTP+WebSocket gateway (`server/gateway.ts`, port `8080`) and opens an instant public HTTPS link (`https://<random>.trycloudflare.com`) via Cloudflare Quick Tunnel (also supports `./server/play.sh --tailscale`, `./server/play.sh --local`, and `./server/play.sh --openfront`).
3. Adds a collapsible **🤖 Oscar-AI** corner pill directly in the browser:
   - Open the printed link → click **Create Lobby** (the lobby code is **auto-detected** automatically!).
   - Click **🤖 Oscar-AI → `+ Add Oscar-AI`** (or `+3 AIs`) to drop Oscar-AI straight into your lobby with 1 click.
   - Click **📋 Copy Friend Link** and paste it in Discord — your friends click the link and drop straight into your lobby!

### 3. Manual CLI Invite (Optional)

If you prefer running `./server/start_server.sh` manually or inviting AIs from a separate terminal:

```bash
./server/join_ai.sh <INVITE_CODE> OscarAI
```

Need multiple AIs in the same lobby? Run `./server/join_ai.sh <INVITE_CODE> OscarAI-2` in another terminal, or pass `--host <IP>` / `--ruleset openfront` as needed.

---

## Verification & Test Suites

```bash
# 1. Rust headless simulator unit tests (fallout clear, structure capture, nuke decay, enclave annexation, full sim)
cargo test --release --workspace --exclude front-sim-py

# 2. 44-check TypeScript <-> Rust exact formula & map parity suite
cargo build --release -p front-sim --bin front_sim_parity
(cd vendor/OpenFrontIO && npx tsx ../../parity/verify_ts_rust_parity.ts)

# 3. Live Private-Lobby Invite-Code End-to-End Test (boots real cluster server, joins by code, plays live!)
cargo build --release -p front-live-client
(cd vendor/OpenFrontIO && npx tsx ../../server/run_e2e_test.ts)

# 4. PyTorch <-> Pure-Rust numerical equivalence (< 1e-4) & vectorized env tests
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
