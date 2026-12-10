/**
 * Self-contained E2E runner:
 * 1. Spawns the real vendored OpenFrontIO cluster server (`npm run start:server-dev`)
 * 2. Waits until Worker 0 (:3001) responds to `/api/game/TESTCODE/exists`
 * 3. Runs `server/verify_e2e_lobby.ts` (creates real private lobby with FrontWars 72% rules,
 *    launches `join_lobby.ts --code <INVITE_CODE>`, verifies join, spawn, and live combat intents!)
 * 4. Cleanly shuts down the server process group.
 */
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const ofRoot = path.join(repoRoot, "vendor/OpenFrontIO");

async function waitForServer(url: string, timeoutMs = 25_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const resp = await fetch(url);
      if (resp.ok || resp.status === 404 || resp.status === 200) {
        return;
      }
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 300));
  }
  throw new Error(`Timed out waiting for server at ${url}`);
}

async function main() {
  console.log("[E2E Runner] Starting real OpenFrontIO/FrontWars local server...");
  const srv = spawn(
    "npx",
    ["tsx", "src/server/Server.ts"],
    {
      cwd: ofRoot,
      env: {
        ...process.env,
        GAME_ENV: "dev",
        TURNSTILE_SITE_KEY: "1x00000000000000000000AA",
        API_KEY: "dev-api-key",
        ADMIN_BOT_API_KEY: "WARNING_DEV_ADMIN_BOT_KEY_DO_NOT_USE_IN_PRODUCTION",
        DOMAIN: "localhost",
        GIT_COMMIT: "DEV",
        NUM_WORKERS: "2",
      },
      detached: true,
      stdio: ["ignore", "pipe", "pipe"],
    },
  );

  let srvErr = "";
  srv.stderr?.on("data", (d) => {
    srvErr += d.toString();
  });

  const killServer = () => {
    try {
      if (srv.pid) process.kill(-srv.pid, "SIGTERM");
    } catch {
      // already exited
    }
  };

  try {
    await waitForServer("http://localhost:3001/api/game/TESTCODE/exists");
    console.log("[E2E Runner] Server ready on :3000/:3001/:3002!");

    const exitCode = await new Promise<number>((resolve) => {
      const testProc = spawn(
        "npx",
        ["tsx", path.join(repoRoot, "server/verify_e2e_lobby.ts")],
        { cwd: ofRoot, stdio: "inherit" },
      );
      testProc.on("close", (code) => resolve(code ?? 1));
    });

    if (exitCode !== 0) {
      throw new Error(`verify_e2e_lobby.ts exited with code ${exitCode}`);
    }
  } finally {
    killServer();
  }
}

main().catch((err) => {
  console.error("[E2E Runner] FAILED:", err);
  process.exit(1);
});
