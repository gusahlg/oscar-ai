/**
 * Single-Port HTTP + WebSocket Gateway & In-Browser Oscar-AI Controller.
 *
 * Exposes the entire self-hosted FrontWars / OpenFrontIO multiplayer stack
 * (Master :3000 + Workers :3001..:300N + Oscar-AI launcher API + floating browser UI)
 * through ONE single port (default 8080), so Cloudflare Quick Tunnel or Tailscale Funnel
 * can share ONE clickable HTTPS URL with zero domain setup and zero installs for friends!
 */
import { ChildProcess, execFile } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { killProcessTree, rustBinaryPath, spawnTsx } from "./platform.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

interface Args {
  port: number;
  masterPort: number;
  baseWorkerPort: number;
  numWorkers: number;
  ruleset: "frontwars" | "openfront";
  publicUrl: string;
}

function parseArgs(): Args {
  const argv = process.argv.slice(2);
  const get = (flag: string, def: string) => {
    const i = argv.indexOf(flag);
    return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
  };
  const rs = get("--ruleset", "frontwars").toLowerCase() === "openfront" ? "openfront" : "frontwars";
  return {
    port: parseInt(get("--port", "8080"), 10),
    masterPort: parseInt(get("--master-port", "3000"), 10),
    baseWorkerPort: parseInt(get("--base-worker-port", "3001"), 10),
    numWorkers: parseInt(get("--num-workers", "2"), 10),
    ruleset: rs,
    publicUrl: get("--public-url", ""),
  };
}

interface ActiveAi {
  id: number;
  code: string;
  name: string;
  modelId: string;
  modelLabel: string;
  computeHost: string;
  ruleset: string;
  status: "joining" | "lobby" | "running" | "exited";
  startedAt: number;
  lastLine: string;
  telemetry: string;
  proc: ChildProcess;
}

interface ModelOption {
  id: string;
  label: string;
  path: string;
}

const args = parseArgs();
let dynamicPublicUrl = args.publicUrl;
let autoJoinCount = 0; // Optional 0..4: automatically spawn N Oscar-AI bots whenever a private lobby is created
let selectedModelId = "auto"; // "auto" | "v7t" | "v7m" | "v6"
let selectedComputeHost = "local"; // "local" | remote ssh host (e.g. "louise-pc")
const candidateSshHosts = (process.env.OSCAR_SSH_HOSTS ?? "louise-pc")
  .split(",")
  .map((s) => s.trim())
  .filter((s) => /^[a-zA-Z0-9._@-]+$/.test(s));
const readySshHosts = new Set<string>();

function probeSshHosts(): void {
  const bin = rustBinaryPath(repoRoot, "front-live-client");
  for (const host of candidateSshHosts) {
    execFile(
      "ssh",
      ["-o", "BatchMode=yes", "-o", "ConnectTimeout=2", "-T", host, "test", "-x", bin],
      { timeout: 4000 },
      (err) => {
        if (!err) {
          if (!readySshHosts.has(host)) {
            console.log(`[gateway] Remote SSH AI compute ready: ${host}`);
          }
          readySshHosts.add(host);
        } else {
          readySshHosts.delete(host);
        }
      },
    );
  }
}
probeSshHosts();
setInterval(probeSshHosts, 60_000).unref();

function listAvailableHosts(): { id: string; label: string }[] {
  const out = [{ id: "local", label: "Local CPU" }];
  for (const host of candidateSshHosts) {
    if (readySshHosts.has(host)) {
      out.push({ id: host, label: `${host} (SSH)` });
    }
  }
  return out;
}

function resolveComputeHost(requested?: string): string {
  const h = (requested || selectedComputeHost || "local").trim();
  if (h !== "local" && readySshHosts.has(h)) return h;
  return "local";
}
const activeAis = new Map<number, ActiveAi>();
let nextAiId = 1;
let lastLobbyCode = "";
let lastLobbyPath = "";
let createRoundRobin = 0;

function simpleHash(str: string): number {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    hash = (hash << 5) - hash + ch;
    hash |= 0;
  }
  return Math.abs(hash);
}

function lobbyWorkerPath(code: string): string {
  const wIdx = simpleHash(code) % args.numWorkers;
  return `/w${wIdx}/game/${code}`;
}

function listAvailableModels(ruleset: "frontwars" | "openfront"): ModelOption[] {
  const wdir = path.join(repoRoot, "weights");
  const isOf = ruleset === "openfront";
  const pickFirst = (candidates: string[]): string | null => {
    for (const rel of candidates) {
      const full = path.join(wdir, rel);
      if (fs.existsSync(full)) return full;
    }
    return null;
  };
  const v7tPath = pickFirst(
    isOf
      ? ["strategy_net_openfront_v7t.fwai", "strategy_net_v7t.fwai"]
      : ["strategy_net_v7t.fwai", "strategy_net_openfront_v7t.fwai"],
  );
  const v7mPath = pickFirst(
    isOf
      ? ["strategy_net_openfront_v7m.fwai", "strategy_net_v7m.fwai"]
      : ["strategy_net_v7m.fwai", "strategy_net_openfront_v7m.fwai"],
  );
  const v6Path = pickFirst(
    isOf
      ? ["strategy_net_openfront_v6.fwai", "strategy_net_openfront.fwai", "strategy_net_v6.fwai", "strategy_net.fwai"]
      : ["strategy_net_v6.fwai", "strategy_net.fwai", "strategy_net_openfront.fwai"],
  );
  const bestPath =
    v7tPath ||
    v7mPath ||
    pickFirst(
      isOf
        ? ["strategy_net_openfront.fwai", "strategy_net.fwai"]
        : ["strategy_net.fwai", "strategy_net_openfront.fwai"],
    ) ||
    v6Path ||
    path.join(wdir, "strategy_net.fwai");

  const opts: ModelOption[] = [{ id: "auto", label: "Auto (Best)", path: bestPath }];
  if (v7tPath) opts.push({ id: "v7t", label: "v7-Titan (80M)", path: v7tPath });
  if (v7mPath) opts.push({ id: "v7m", label: "v7-Fast (15M)", path: v7mPath });
  if (v6Path) opts.push({ id: "v6", label: "v6 (2.66M)", path: v6Path });
  return opts;
}

function resolveModelOption(ruleset: "frontwars" | "openfront", modelId?: string): ModelOption {
  const opts = listAvailableModels(ruleset);
  const wanted = (modelId || selectedModelId || "auto").toLowerCase();
  return opts.find((o) => o.id === wanted) || opts[0];
}

function spawnOscarAi(code: string, customName?: string, modelId?: string, computeHost?: string): ActiveAi {
  const cleanCode = code.trim().replace(/^.*\/w\d+\//, "").replace(/[?#].*$/, "");
  if (!/^[A-Za-z0-9_-]{4,32}$/.test(cleanCode)) {
    throw new Error(`Invalid lobby invite code: '${code}'`);
  }
  const id = nextAiId++;
  const chosenModel = resolveModelOption(args.ruleset, modelId);
  const chosenHost = resolveComputeHost(computeHost);
  const defaultPrefix =
    chosenModel.id === "v7t"
      ? "OscarTitan"
      : chosenModel.id === "v7m"
        ? "OscarFast"
        : chosenModel.id === "v6"
          ? "OscarV6"
          : "OscarAI";
  const usedNames = new Set(
    [...activeAis.values()]
      .filter((a) => a.code === cleanCode && a.status !== "exited")
      .map((a) => a.name),
  );
  let name = customName && customName.trim().length > 0 ? customName.trim().slice(0, 20) : defaultPrefix;
  if (!customName || customName.trim().length === 0) {
    if (usedNames.has(name)) {
      let n = 2;
      while (usedNames.has(`${defaultPrefix}_${n}`)) n++;
      name = `${defaultPrefix}_${n}`;
    }
  }

  const rustBin = rustBinaryPath(repoRoot, "front-live-client");
  const startWeights = path.join(repoRoot, "weights/start_net.fwai");
  const strategyWeights = chosenModel.path;
  const joinScript = path.join(repoRoot, "server/join_lobby.ts");

  const childEnv: NodeJS.ProcessEnv = {
    ...process.env,
    FRONTWARS_RULES: args.ruleset === "frontwars" ? "1" : "0",
  };

  const joinArgs = [
    joinScript,
    "--code",
    cleanCode,
    "--name",
    name,
    "--host",
    "127.0.0.1",
    "--num-workers",
    String(args.numWorkers),
    "--base-port",
    String(args.baseWorkerPort),
    "--ruleset",
    args.ruleset,
    "--start-weights",
    startWeights,
    "--strategy-weights",
    strategyWeights,
    "--rust-bin",
    rustBin,
  ];
  if (chosenHost !== "local") {
    joinArgs.push("--ssh-host", chosenHost);
  }

  const proc = spawnTsx(
    path.join(repoRoot, "vendor/OpenFrontIO"),
    joinArgs,
    {
      env: childEnv,
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  const entry: ActiveAi = {
    id,
    code: cleanCode,
    name,
    modelId: chosenModel.id,
    modelLabel: chosenModel.label,
    computeHost: chosenHost,
    ruleset: args.ruleset,
    status: "joining",
    startedAt: Date.now(),
    lastLine: "Connecting...",
    telemetry: "Connecting...",
    proc,
  };
  activeAis.set(id, entry);

  const onData = (buf: Buffer) => {
    const lines = buf
      .toString("utf8")
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    for (const line of lines) {
      entry.lastLine = line.slice(0, 140);
      if (line.includes("LOBBY_JOINED")) {
        if (entry.status === "joining") {
          entry.status = "lobby";
          entry.telemetry = "Ready in lobby";
        }
      } else if (line.includes("PRESTART") || line.includes("GAME_START") || line.includes("Sent SPAWN")) {
        entry.status = "running";
        entry.telemetry = "Playing";
      } else if (line.includes("GAME_OVER")) {
        entry.telemetry = "Match finished";
      } else if (line.includes("alive=false")) {
        entry.status = "running";
        entry.telemetry = "Eliminated";
      } else {
        const m = line.match(/land=([0-9.]+)%.*troops=(\d+).*gold=(\d+).*avgMs=([0-9.]+)/);
        if (m) {
          entry.status = "running";
          const kTroops = Math.round(Number(m[2]) / 1000);
          entry.telemetry = `${m[1]}% land • ${kTroops}k • ${m[4]}ms`;
        } else {
          const m2 = line.match(/land=([0-9.]+)%.*avgMs=([0-9.]+)/);
          if (m2) {
            entry.status = "running";
            entry.telemetry = `${m2[1]}% land • ${m2[2]}ms`;
          }
        }
      }
      process.stdout.write(`[AI:${name}] ${line}\n`);
    }
  };
  proc.stdout?.on("data", onData);
  proc.stderr?.on("data", onData);
  proc.on("error", (err) => {
    entry.status = "exited";
    entry.lastLine = `Spawn error: ${err.message}`;
    process.stderr.write(`[AI:${name}] Spawn error: ${err.message}\n`);
  });
  proc.on("exit", (exitCode) => {
    entry.status = "exited";
    entry.lastLine = `Exited (code ${exitCode ?? "signal"})`;
    setTimeout(() => activeAis.delete(id), 30_000);
  });
  return entry;
}

function stopAllAis(id?: number): number {
  let stopped = 0;
  for (const [aid, entry] of activeAis.entries()) {
    if (id !== undefined && aid !== id) continue;
    if (entry.status !== "exited") {
      killProcessTree(entry.proc);
      entry.status = "exited";
      stopped++;
    }
  }
  return stopped;
}

/**
 * Strip third-party ad networks, anti-adblock scripts, trackers, and official-server calls
 * from the self-hosted HTML shell so Create Lobby works offline on the first click with ZERO ads.
 */
function sanitizeLocalHtml(html: string, ruleset: "frontwars" | "openfront"): string {
  // Strip ONLY individual third-party ad/tracker <script> tags (per-tag callback guarantees we
  // NEVER cross a </script> boundary or accidentally remove BOOTSTRAP_CONFIG / main app bundle!).
  let out = html.replace(/<script\b[^>]*>[\s\S]*?<\/script>/gi, (tag) => {
    if (
      /id=["']HgWESkOz["']/i.test(tag) ||
      /(?:cdn\.intergient\.com\/|sdk\.crazygames\.com\/|googletagmanager\.com\/gtag|cloudflareinsights\.com\/beacon|challenges\.cloudflare\.com\/turnstile)/i.test(
        tag,
      )
    ) {
      return "";
    }
    return tag;
  });
  // Pre-boot local offline shim + FrontWars rules flag + zero-ad CSS (runs BEFORE client bundle!)
  const fwFlag = ruleset === "frontwars" ? "globalThis.__FRONTWARS_RULES__=true;" : "";
  const localHead = `
<script>
${fwFlag}
(function(){
  try { localStorage.setItem("apiHost", window.location.origin + "/oscar-api"); } catch (e) {}
  window.adsEnabled = false;
  window.ramp = {
    que: [],
    passiveMode: true,
    setUserProfile: function() {},
    addUnits: function() { return Promise.resolve(); },
    displayUnits: function() {},
    destroyUnits: function() { return Promise.resolve(); },
    changePath: function() { return Promise.resolve(); }
  };
  window.googletag = window.googletag || { cmd: [], pubads: function() { return { set: function() {} }; } };
  window.gtag = function() {};
})();
</script>
<style id="oscar-adfree-css">
  :root { --top-ad-height: 0px !important; --top-ad-pad: 0px !important; }
  homepage-promos, in-game-promo, featured-stream, marketing-consent-toast,
  purchase-nudge-modal, jj-pack-modal, .ad, [id^="pw-"], #adBanner,
  #celtra-skin-container-top, .fc-consent-root, .fc-ccpa-root, .fc-dns-link,
  ins.adsbygoogle { display: none !important; visibility: hidden !important; height: 0 !important; }
</style>`;
  if (out.includes("<head>")) {
    out = out.replace("<head>", `<head>${localHead}`);
  } else {
    out = localHead + out;
  }
  const widget = buildWidgetScript(ruleset);
  if (out.includes("</body>")) {
    out = out.replace("</body>", `${widget}</body>`);
  } else {
    out += widget;
  }
  return out;
}

/** Sleek, non-intrusive floating in-browser Oscar-AI widget injected cleanly into the SPA shell. */
function buildWidgetScript(ruleset: "frontwars" | "openfront"): string {
  const fwFlag = ruleset === "frontwars" ? "window.__FRONTWARS_RULES__ = true;" : "";
  const rulesLabel =
    ruleset === "frontwars"
      ? "FrontWars Rules (72%) • Ad-Free Local"
      : "OpenFrontIO v35 Rules • Ad-Free Local";
  return `
<script>
${fwFlag}
(function() {
  if (window.__OSCAR_AI_WIDGET_LOADED__) return;
  window.__OSCAR_AI_WIDGET_LOADED__ = true;

  function detectCodeFromUrl() {
    const gm = window.location.pathname.match(/\\/(?:w\\d+\\/)?game\\/([A-Za-z0-9_-]{4,32})/);
    if (gm) return gm[1];
    const m = window.location.pathname.match(/\\/w\\d+\\/(?!api|assets|maps|game)([A-Za-z0-9_-]{4,32})/);
    if (m) return m[1];
    const hash = window.location.hash || "";
    const hm = hash.match(/join=([A-Za-z0-9_-]{4,32})/);
    if (hm) return hm[1];
    return "";
  }

  function mount() {
    if (!document.body) { setTimeout(mount, 150); return; }
    const root = document.createElement("div");
    root.id = "oscar-ai-widget";
    root.style.cssText = "position:fixed;bottom:14px;right:14px;z-index:999999;font-family:system-ui,-apple-system,sans-serif;font-size:13px;color:#f1f5f9;";

    const pill = document.createElement("button");
    pill.textContent = "🤖 Oscar-AI";
    pill.style.cssText = "background:linear-gradient(135deg,#0f172a,#1e293b);color:#38bdf8;border:1px solid #38bdf8;border-radius:999px;padding:7px 14px;font-weight:700;cursor:pointer;box-shadow:0 6px 20px rgba(0,0,0,0.45);display:flex;align-items:center;gap:6px;";

    const panel = document.createElement("div");
    panel.style.cssText = "display:none;width:300px;background:rgba(15,23,42,0.95);backdrop-filter:blur(10px);border:1px solid rgba(56,189,248,0.45);border-radius:12px;padding:12px;box-shadow:0 12px 32px rgba(0,0,0,0.6);margin-bottom:8px;";
    panel.innerHTML = \`
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <div>
          <div style="font-weight:800;color:#38bdf8;font-size:14px;">🤖 Oscar-AI Lobby Control</div>
          <div style="font-size:11px;color:#94a3b8;">${rulesLabel}</div>
        </div>
        <button id="oscar-close" style="background:none;border:none;color:#94a3b8;font-size:16px;cursor:pointer;padding:2px 6px;">✕</button>
      </div>
      <div style="margin-bottom:8px;">
        <label style="font-size:11px;color:#cbd5e1;display:block;margin-bottom:3px;">Lobby Invite Code (auto-detected):</label>
        <input id="oscar-code" placeholder="Create a lobby first..." style="width:100%;box-sizing:border-box;background:#020617;border:1px solid #334155;border-radius:6px;padding:6px 8px;color:#f8fafc;font-family:monospace;font-size:12px;" />
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;background:rgba(2,6,23,0.6);border:1px solid #1e293b;border-radius:7px;padding:5px 8px;">
        <span style="font-size:11px;color:#cbd5e1;">AI Brain:</span>
        <select id="oscar-model" style="background:#0f172a;color:#38bdf8;border:1px solid #334155;border-radius:5px;padding:2px 6px;font-size:11px;font-weight:700;cursor:pointer;">
          <option value="auto">Auto (Best)</option>
        </select>
      </div>
      <div id="oscar-host-row" style="display:none;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;background:rgba(2,6,23,0.6);border:1px solid #1e293b;border-radius:7px;padding:5px 8px;">
        <span style="font-size:11px;color:#cbd5e1;">Run Brain On:</span>
        <select id="oscar-host" style="background:#0f172a;color:#a78bfa;border:1px solid #334155;border-radius:5px;padding:2px 6px;font-size:11px;font-weight:700;cursor:pointer;">
          <option value="local">Local CPU</option>
        </select>
      </div>
      <div style="display:flex;gap:5px;margin-bottom:6px;">
        <button id="oscar-add1" style="flex:1;background:#0284c7;color:#fff;border:none;border-radius:7px;padding:7px 8px;font-weight:700;cursor:pointer;font-size:12px;">+ Add Oscar-AI</button>
        <button id="oscar-add3" style="background:#0f766e;color:#fff;border:none;border-radius:7px;padding:7px 9px;font-weight:700;cursor:pointer;font-size:12px;">+3</button>
        <button id="oscar-addmix" title="Add 1 of each installed model size (Titan + Fast + v6)" style="display:none;background:#6d28d9;color:#fff;border:none;border-radius:7px;padding:7px 8px;font-weight:700;cursor:pointer;font-size:11px;">+1 Each</button>
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;background:rgba(2,6,23,0.6);border:1px solid #1e293b;border-radius:7px;padding:5px 8px;">
        <span style="font-size:11px;color:#cbd5e1;">Auto-add on Create Lobby:</span>
        <select id="oscar-autojoin" style="background:#0f172a;color:#38bdf8;border:1px solid #334155;border-radius:5px;padding:2px 6px;font-size:11px;font-weight:700;cursor:pointer;">
          <option value="0">Off</option>
          <option value="1">1 AI</option>
          <option value="2">2 AIs</option>
          <option value="3">3 AIs</option>
          <option value="4">4 AIs</option>
        </select>
      </div>
      <div style="display:flex;gap:6px;margin-bottom:8px;">
        <button id="oscar-copy" style="flex:1;background:#334155;color:#f8fafc;border:none;border-radius:7px;padding:6px 8px;font-weight:600;cursor:pointer;font-size:12px;">📋 Copy Friend Link</button>
        <button id="oscar-stop" style="background:#7f1d1d;color:#fecaca;border:none;border-radius:7px;padding:6px 10px;font-weight:600;cursor:pointer;font-size:12px;">Stop</button>
      </div>
      <div id="oscar-status" style="font-size:11px;color:#94a3b8;max-height:95px;overflow:auto;line-height:1.4;"></div>
    \`;

    root.appendChild(panel);
    root.appendChild(pill);
    document.body.appendChild(root);

    const codeInput = panel.querySelector("#oscar-code");
    const statusEl = panel.querySelector("#oscar-status");
    const modelSel = panel.querySelector("#oscar-model");
    const hostRow = panel.querySelector("#oscar-host-row");
    const hostSel = panel.querySelector("#oscar-host");
    const add1Btn = panel.querySelector("#oscar-add1");
    const addMixBtn = panel.querySelector("#oscar-addmix");
    const autoJoinSel = panel.querySelector("#oscar-autojoin");
    let open = false;
    let latestLobbyPath = "";
    let serverPublicUrl = "";
    let lastModelsSig = "";
    let lastHostsSig = "";
    let cachedModels = [];

    function syncAddButtonLabel() {
      const m = modelSel.value || "auto";
      add1Btn.textContent = m === "v7t" ? "+ Add Titan" : m === "v7m" ? "+ Add Fast" : m === "v6" ? "+ Add v6" : "+ Add Oscar-AI";
    }

    function setOpen(v) {
      open = v;
      panel.style.display = open ? "block" : "none";
      if (open) refreshStatus();
    }
    pill.onclick = () => setOpen(!open);
    panel.querySelector("#oscar-close").onclick = () => setOpen(false);
    modelSel.onchange = async () => {
      syncAddButtonLabel();
      try {
        await fetch("/oscar-ai/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ modelId: modelSel.value || "auto" }),
        });
      } catch (e) {}
    };
    hostSel.onchange = async () => {
      try {
        await fetch("/oscar-ai/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ computeHost: hostSel.value || "local" }),
        });
      } catch (e) {}
    };
    autoJoinSel.onchange = async () => {
      try {
        await fetch("/oscar-ai/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ autoJoinCount: Number(autoJoinSel.value) || 0 }),
        });
      } catch (e) {}
    };

    async function stopSingleAi(id) {
      try {
        await fetch("/oscar-ai/stop", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        });
        refreshStatus();
      } catch (e) {}
    }

    async function refreshStatus() {
      try {
        const urlCode = detectCodeFromUrl();
        const r = await fetch("/oscar-ai/status");
        const data = await r.json();
        const detected = urlCode || data.lastLobbyCode || "";
        latestLobbyPath = data.lastLobbyPath || (urlCode ? window.location.pathname : "");
        serverPublicUrl = (data.publicUrl || "").replace(/\\/+$/, "");
        if (Array.isArray(data.availableModels) && !modelSel.matches(":focus")) {
          cachedModels = data.availableModels;
          const sig = data.availableModels.map(m => m.id + ":" + m.label).join("|");
          if (sig !== lastModelsSig) {
            lastModelsSig = sig;
            modelSel.innerHTML = data.availableModels
              .map(m => \`<option value="\${m.id}">\${m.label}</option>\`)
              .join("");
          }
          if (typeof data.selectedModelId === "string") {
            modelSel.value = data.selectedModelId;
          }
          syncAddButtonLabel();
          const nonAuto = data.availableModels.filter(m => m.id !== "auto");
          addMixBtn.style.display = nonAuto.length >= 2 ? "inline-block" : "none";
        }
        if (Array.isArray(data.availableHosts) && !hostSel.matches(":focus")) {
          const hSig = data.availableHosts.map(h => h.id + ":" + h.label).join("|");
          if (hSig !== lastHostsSig) {
            lastHostsSig = hSig;
            hostSel.innerHTML = data.availableHosts
              .map(h => \`<option value="\${h.id}">\${h.label}</option>\`)
              .join("");
          }
          if (typeof data.selectedComputeHost === "string") {
            hostSel.value = data.selectedComputeHost;
          }
          hostRow.style.display = data.availableHosts.length >= 2 ? "flex" : "none";
        }
        if (typeof data.autoJoinCount === "number" && !autoJoinSel.matches(":focus")) {
          autoJoinSel.value = String(data.autoJoinCount);
        }
        if (detected && !codeInput.matches(":focus")) {
          codeInput.value = detected;
        }
        const live = (data.activeAIs || []).filter(a => a.status !== "exited");
        pill.textContent = live.length > 0 ? \`🤖 Oscar-AI (\${live.length})\` : "🤖 Oscar-AI";
        if (live.length === 0) {
          statusEl.textContent = detected ? \`Ready to join lobby \${detected}\` : "Click 'Create Lobby' in the game first.";
        } else {
          statusEl.innerHTML = live.map(a => {
            const dot = a.telemetry === "Eliminated" ? "#64748b" : a.status === "running" ? "#22c55e" : a.status === "lobby" ? "#38bdf8" : "#f59e0b";
            const bCol = a.modelId === "v7t" ? "#a855f7" : a.modelId === "v7m" ? "#0ea5e9" : a.modelId === "v6" ? "#64748b" : "#14b8a6";
            const bTxt = a.modelId === "v7t" ? "80M" : a.modelId === "v7m" ? "15M" : a.modelId === "v6" ? "v6" : "Best";
            const hTag = a.computeHost && a.computeHost !== "local" ? \` <span style="color:#a78bfa;font-size:9px;">@\${a.computeHost}</span>\` : "";
            return \`<div style="display:flex;align-items:center;justify-content:space-between;gap:4px;margin-bottom:2px;">
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:\${dot};margin-right:4px;"></span>
                <span style="display:inline-block;font-size:9px;font-weight:700;background:\${bCol};color:#fff;border-radius:4px;padding:0 4px;margin-right:4px;">\${bTxt}</span>
                <b>\${a.name}</b>\${hTag} — \${a.telemetry || a.status}
              </span>
              <button data-stop-id="\${a.id}" title="Remove \${a.name}" style="background:none;border:none;color:#f87171;cursor:pointer;font-size:12px;padding:0 3px;">✕</button>
            </div>\`;
          }).join("");
          statusEl.querySelectorAll("button[data-stop-id]").forEach(btn => {
            btn.onclick = () => stopSingleAi(Number(btn.getAttribute("data-stop-id")));
          });
        }
      } catch (e) {}
    }

    async function addAis(count, explicitModelId) {
      const code = (codeInput.value || detectCodeFromUrl()).trim();
      if (!code) {
        statusEl.textContent = "Create a private lobby first (or paste an invite code above).";
        return;
      }
      const mId = explicitModelId || modelSel.value || "auto";
      const cHost = hostSel.value || "local";
      statusEl.textContent = \`Joining \${count} Oscar-AI bot(s) to \${code}...\`;
      try {
        const r = await fetch("/oscar-ai/join", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ code, count, modelId: mId, computeHost: cHost }),
        });
        const d = await r.json();
        if (!r.ok) statusEl.textContent = "Error: " + (d.error || r.status);
        else refreshStatus();
      } catch (e) {
        statusEl.textContent = "Request failed: " + e;
      }
    }

    panel.querySelector("#oscar-add1").onclick = () => addAis(1);
    panel.querySelector("#oscar-add3").onclick = () => addAis(3);
    addMixBtn.onclick = async () => {
      const nonAuto = cachedModels.filter(m => m.id !== "auto");
      for (const m of nonAuto) {
        await addAis(1, m.id);
      }
    };
    panel.querySelector("#oscar-stop").onclick = async () => {
      await fetch("/oscar-ai/stop", { method: "POST" });
      refreshStatus();
    };
    panel.querySelector("#oscar-copy").onclick = async () => {
      const code = (codeInput.value || detectCodeFromUrl()).trim();
      const isLocal = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
      const baseOrigin = (isLocal && serverPublicUrl && serverPublicUrl.startsWith("https://"))
        ? serverPublicUrl
        : window.location.origin;
      let link = baseOrigin + window.location.pathname + window.location.search + window.location.hash;
      if (code) {
        if (window.location.pathname.includes("/game/" + code)) {
          link = baseOrigin + window.location.pathname;
        } else if (latestLobbyPath && latestLobbyPath.includes(code)) {
          link = \`\${baseOrigin}\${latestLobbyPath}\`;
        } else {
          link = \`\${baseOrigin}/game/\${code}\`;
        }
      }
      try {
        await navigator.clipboard.writeText(link);
        statusEl.textContent = "Copied friend link: " + link;
      } catch {
        statusEl.textContent = "Share link: " + link;
      }
    };

    setInterval(refreshStatus, 2500);
    refreshStatus();
  }
  mount();
})();
</script>`;
}

function resolveUpstream(urlPath: string, acceptHeader: string, isUpgrade: boolean): { port: number; path: string; isCreateGame: boolean } {
  const [pathname, query] = urlPath.split("?");
  const qs = query ? `?${query}` : "";

  if (pathname === "/api/create_game" || pathname === "/api/adminbot/create_game") {
    const workerIdx = createRoundRobin++ % args.numWorkers;
    return { port: args.baseWorkerPort + workerIdx, path: urlPath, isCreateGame: true };
  }

  const wm = pathname.match(/^\/w(\d+)(\/.*)?$/);
  if (wm) {
    const workerIdx = parseInt(wm[1], 10);
    const subPath = wm[2] || "/";
    const port = args.baseWorkerPort + (workerIdx % args.numWorkers);
    // Browser HTML page navigation to /w0/game/<gameID> must hit Master's SPA index.html!
    const wantsHtml = !isUpgrade && acceptHeader.includes("text/html") && !subPath.startsWith("/api") && !subPath.startsWith("/assets") && !subPath.startsWith("/maps");
    if (wantsHtml) {
      return { port: args.masterPort, path: urlPath, isCreateGame: false };
    }
    const isCreate = subPath === "/api/create_game" || subPath === "/api/adminbot/create_game";
    return { port, path: `${subPath}${qs}`, isCreateGame: isCreate };
  }

  return { port: args.masterPort, path: urlPath, isCreateGame: false };
}

function readJsonBody(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      try {
        const txt = Buffer.concat(chunks).toString("utf8").trim();
        resolve(txt ? JSON.parse(txt) : {});
      } catch (e) {
        reject(e);
      }
    });
    req.on("error", reject);
  });
}

const server = http.createServer(async (req, res) => {
  const reqUrl = req.url || "/";
  const pathname = reqUrl.split("?")[0];

  // Built-in Oscar-AI Control Endpoints
  if (pathname === "/oscar-ai/status" && req.method === "GET") {
    const models = listAvailableModels(args.ruleset).map(({ id, label }) => ({ id, label }));
    const hosts = listAvailableHosts();
    res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
    res.end(
      JSON.stringify({
        ruleset: args.ruleset,
        lastLobbyCode,
        lastLobbyPath,
        publicUrl: dynamicPublicUrl,
        autoJoinCount,
        selectedModelId,
        availableModels: models,
        selectedComputeHost: resolveComputeHost(),
        availableHosts: hosts,
        activeAIs: [...activeAis.values()].map(({ proc: _p, ...rest }) => rest),
      }),
    );
    return;
  }
  if (pathname === "/oscar-ai/config" && req.method === "POST") {
    try {
      const body = await readJsonBody(req);
      if (typeof body.autoJoinCount === "number") {
        autoJoinCount = Math.max(0, Math.min(4, Math.floor(body.autoJoinCount)));
        console.log(`[gateway] Set autoJoinCount=${autoJoinCount}`);
      }
      if (typeof body.modelId === "string") {
        const resolved = resolveModelOption(args.ruleset, body.modelId);
        selectedModelId = resolved.id;
        console.log(`[gateway] Set selectedModelId=${selectedModelId} (${resolved.label})`);
      }
      if (typeof body.computeHost === "string") {
        selectedComputeHost = resolveComputeHost(body.computeHost);
        console.log(`[gateway] Set selectedComputeHost=${selectedComputeHost}`);
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, autoJoinCount, selectedModelId, selectedComputeHost }));
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid json" }));
    }
    return;
  }
  // Local offline-first stub for OpenFront's account/cluster API (`/oscar-api/*`),
  // preventing the client from ever hitting `localhost:8787` or official `api.openfront.io` servers!
  if (pathname.startsWith("/oscar-api/")) {
    const sub = pathname.slice("/oscar-api".length);
    const cors = {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization",
    };
    if (req.method === "OPTIONS") {
      res.writeHead(204, cors);
      res.end();
      return;
    }
    if (sub === "/cluster.json") {
      // Returning HTTP 404 (< 500) explicitly tells ServerList.ts that the local backend is reachable
      // while keeping routing cleanly in same-origin fallback mode (zero "can't reach OpenFront servers"!).
      res.writeHead(404, cors);
      res.end(JSON.stringify({ error: "local_only_mode" }));
      return;
    }
    if (sub === "/users/@me/experiments") {
      res.writeHead(200, cors);
      res.end(JSON.stringify({ experiments: {} }));
      return;
    }
    if (sub.startsWith("/users/@me")) {
      res.writeHead(401, cors);
      res.end(JSON.stringify({ error: "local_guest_mode" }));
      return;
    }
    if (sub.includes("leaderboard") || sub === "/scenarios") {
      res.writeHead(200, cors);
      res.end("[]");
      return;
    }
    res.writeHead(200, cors);
    res.end("{}");
    return;
  }
  if (pathname === "/oscar-ai/join" && req.method === "POST") {
    try {
      const body = await readJsonBody(req);
      const code = String(body.code || lastLobbyCode || "").trim();
      const count = Math.max(1, Math.min(8, Number(body.count ?? 1)));
      const name = typeof body.name === "string" ? body.name : undefined;
      const modelId = typeof body.modelId === "string" ? body.modelId : undefined;
      const computeHost = typeof body.computeHost === "string" ? body.computeHost : undefined;
      const spawned = [];
      for (let i = 0; i < count; i++) {
        const botName = name && count === 1 ? name : name ? `${name}_${i + 1}` : undefined;
        const entry = spawnOscarAi(code, botName, modelId, computeHost);
        spawned.push({
          id: entry.id,
          name: entry.name,
          modelId: entry.modelId,
          modelLabel: entry.modelLabel,
          computeHost: entry.computeHost,
          code: entry.code,
          status: entry.status,
        });
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, spawned }));
    } catch (err) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: String(err instanceof Error ? err.message : err) }));
    }
    return;
  }
  if (pathname === "/oscar-ai/stop" && req.method === "POST") {
    try {
      const body = await readJsonBody(req);
      const id = typeof body.id === "number" ? body.id : undefined;
      const stopped = stopAllAis(id);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, stopped }));
    } catch {
      const stopped = stopAllAis();
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, stopped }));
    }
    return;
  }

  if (pathname === "/oscar-ai/public-url" && req.method === "POST") {
    const remote = req.socket.remoteAddress || "";
    const isLoopback = remote === "127.0.0.1" || remote === "::1" || remote === "::ffff:127.0.0.1";
    if (!isLoopback) {
      res.writeHead(403, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "loopback only" }));
      return;
    }
    try {
      const body = await readJsonBody(req);
      if (typeof body.url === "string" && /^https?:\/\/[A-Za-z0-9._:-]+$/.test(body.url.trim())) {
        dynamicPublicUrl = body.url.trim();
        console.log(`[gateway] Registered public tunnel URL: ${dynamicPublicUrl}`);
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, publicUrl: dynamicPublicUrl }));
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "invalid json" }));
    }
    return;
  }
  if (pathname === "/cosmetics.json" && req.method === "GET") {
    res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "public, max-age=300" });
    res.end("{}");
    return;
  }

  // Reverse proxy HTTP to Master or Worker
  const target = resolveUpstream(reqUrl, String(req.headers.accept || ""), false);
  const proxyHeaders: http.OutgoingHttpHeaders = {
    ...req.headers,
    host: `127.0.0.1:${target.port}`,
  };
  // Disable upstream compression & conditional 304 caching for HTML, create_game, or Worker JS
  // (prevents stale cached worker bundles from causing lockstep desync when switching rulesets!)
  const accept = String(req.headers.accept || "");
  const isWorkerAsset = /\/(?:Worker|ReplayProcessor)\.worker-[^/]+\.js$/.test(pathname);
  const isWorkerJs = args.ruleset === "frontwars" && isWorkerAsset;
  if (accept.includes("text/html") || target.isCreateGame || isWorkerAsset) {
    delete proxyHeaders["accept-encoding"];
    delete proxyHeaders["if-none-match"];
    delete proxyHeaders["if-modified-since"];
  }

  const proxyReq = http.request(
    {
      hostname: "127.0.0.1",
      port: target.port,
      path: target.path,
      method: req.method,
      headers: proxyHeaders,
    },
    (proxyRes) => {
      const ct = String(proxyRes.headers["content-type"] || "");
      const shouldBufferHtml = ct.includes("text/html") && (proxyRes.statusCode ?? 200) === 200;
      const shouldSniffCreate = target.isCreateGame && (proxyRes.statusCode ?? 200) < 300;
      const shouldPatchWorkerJs = isWorkerJs && (proxyRes.statusCode ?? 200) === 200;

      if (shouldBufferHtml || shouldSniffCreate || shouldPatchWorkerJs) {
        const chunks: Buffer[] = [];
        proxyRes.on("data", (c) => chunks.push(c));
        proxyRes.on("end", () => {
          let body = Buffer.concat(chunks).toString("utf8");
          if (shouldSniffCreate) {
            try {
              const j = JSON.parse(body);
              if (j && typeof j.gameID === "string") {
                lastLobbyCode = j.gameID;
                lastLobbyPath =
                  typeof j.workerIndex === "number"
                    ? `/w${j.workerIndex}/game/${j.gameID}`
                    : lobbyWorkerPath(j.gameID);
                // Purge exited bots from earlier matches when a new lobby/rematch is created
                for (const [aid, a] of activeAis.entries()) {
                  if (a.status === "exited") activeAis.delete(aid);
                }
                console.log(`[gateway] Detected new private lobby: ${lastLobbyCode} (${lastLobbyPath})`);
                // If Auto-Add is enabled, wait 900ms so the human host joins first, then auto-spawn Oscar-AI(s)!
                if (autoJoinCount > 0) {
                  const joinCode = lastLobbyCode;
                  const nBots = autoJoinCount;
                  setTimeout(() => {
                    try {
                      for (let i = 0; i < nBots; i++) {
                        spawnOscarAi(joinCode);
                      }
                      console.log(`[gateway] Auto-added ${nBots} Oscar-AI bot(s) to lobby ${joinCode}`);
                    } catch (e) {
                      console.error(`[gateway] Auto-add error:`, e);
                    }
                  }, 900);
                }
              }
            } catch {}
          }
          if (shouldPatchWorkerJs) {
            body = `globalThis.__FRONTWARS_RULES__=true;\n${body}`;
          }
          if (shouldBufferHtml) {
            body = sanitizeLocalHtml(body, args.ruleset);
          }
          const outHeaders = { ...proxyRes.headers };
          delete outHeaders["content-length"];
          delete outHeaders["content-encoding"];
          delete outHeaders["etag"];
          if (shouldPatchWorkerJs || shouldBufferHtml) {
            outHeaders["cache-control"] = "no-store";
          }
          const buf = Buffer.from(body, "utf8");
          outHeaders["content-length"] = String(buf.length);
          res.writeHead(proxyRes.statusCode ?? 200, outHeaders);
          res.end(buf);
        });
      } else {
        const outHeaders = isWorkerAsset
          ? { ...proxyRes.headers, "cache-control": "no-store" }
          : proxyRes.headers;
        if (isWorkerAsset) delete outHeaders["etag"];
        res.writeHead(proxyRes.statusCode ?? 502, outHeaders);
        proxyRes.pipe(res);
      }
    },
  );

  proxyReq.on("error", (err) => {
    if (!res.headersSent) {
      res.writeHead(502, { "Content-Type": "text/plain" });
    }
    res.end(`Gateway upstream error (${target.port}): ${err.message}`);
  });
  req.pipe(proxyReq);
});

// Raw TCP WebSocket Upgrade Tunnel (zero latency, handles binary zbin frames 100% natively!)
server.on("upgrade", (req, socket, head) => {
  const reqUrl = req.url || "/";
  const target = resolveUpstream(reqUrl, "", true);
  const upstream = net.connect(target.port, "127.0.0.1", () => {
    const hdrLines = [`${req.method} ${target.path} HTTP/1.1`];
    for (let i = 0; i < req.rawHeaders.length; i += 2) {
      const k = req.rawHeaders[i];
      const v = req.rawHeaders[i + 1];
      if (k.toLowerCase() === "host") {
        hdrLines.push(`Host: 127.0.0.1:${target.port}`);
      } else {
        hdrLines.push(`${k}: ${v}`);
      }
    }
    hdrLines.push("", "");
    upstream.write(hdrLines.join("\r\n"));
    if (head && head.length > 0) {
      upstream.write(head);
    }
    upstream.pipe(socket);
    socket.pipe(upstream);
  });
  upstream.on("error", () => socket.destroy());
  socket.on("error", () => upstream.destroy());
});

process.on("SIGINT", () => {
  stopAllAis();
  process.exit(0);
});
process.on("SIGTERM", () => {
  stopAllAis();
  process.exit(0);
});

server.listen(args.port, "0.0.0.0", () => {
  console.log(
    `[gateway] Listening on http://0.0.0.0:${args.port} (ruleset=${args.ruleset}, master=:${args.masterPort}, workers=:${args.baseWorkerPort}..:${args.baseWorkerPort + args.numWorkers - 1})`,
  );
});
