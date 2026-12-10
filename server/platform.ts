/**
 * Cross-platform process, binary, and path helpers for Windows, macOS, and Linux.
 */
import { spawn, spawnSync, ChildProcess, SpawnOptions } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

export const isWindows = process.platform === "win32";

/**
 * Resolve a compiled Cargo binary path (`front-live-client`, `front_sim_parity`, etc.)
 * with the platform-appropriate `.exe` suffix on Windows.
 */
export function rustBinaryPath(repoRoot: string, binName: string, profile = "release"): string {
  const filename = isWindows && !binName.endsWith(".exe") ? `${binName}.exe` : binName;
  return path.join(repoRoot, "target", profile, filename);
}

/**
 * Normalize a user-supplied binary path on Windows so passing
 * `.../front-live-client` transparently resolves `.../front-live-client.exe`.
 */
export function resolveExecutablePath(binPath: string): string {
  if (!isWindows || fs.existsSync(binPath)) {
    return binPath;
  }
  const withExe = `${binPath}.exe`;
  if (fs.existsSync(withExe)) {
    return withExe;
  }
  return binPath;
}

/**
 * Find the local `tsx` CLI entrypoint inside `ofDir/node_modules/tsx` so we can spawn
 * `process.execPath` (`node`) directly without going through `npx.cmd` / `cmd.exe` on Windows.
 */
export function findTsxCli(ofDir: string): string | null {
  const pkgJsonPath = path.join(ofDir, "node_modules", "tsx", "package.json");
  if (fs.existsSync(pkgJsonPath)) {
    try {
      const pkg = JSON.parse(fs.readFileSync(pkgJsonPath, "utf8"));
      const binEntry = typeof pkg.bin === "string" ? pkg.bin : pkg.bin?.tsx;
      if (typeof binEntry === "string") {
        const resolved = path.resolve(path.dirname(pkgJsonPath), binEntry);
        if (fs.existsSync(resolved)) {
          return resolved;
        }
      }
    } catch {
      // Fall through to standard candidate paths.
    }
  }
  for (const rel of ["dist/cli.mjs", "dist/cli.cjs"]) {
    const candidate = path.join(ofDir, "node_modules", "tsx", rel);
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return null;
}

/**
 * Cross-platform helper to run a TypeScript script via `tsx` from `vendor/OpenFrontIO`.
 * Prefers spawning `node <tsx-cli> ...` directly so paths with spaces, signals,
 * and process-tree termination work cleanly on Windows, macOS, and Linux.
 */
export function spawnTsx(
  ofDir: string,
  scriptAndArgs: string[],
  options: SpawnOptions = {},
): ChildProcess {
  const normalizedOpts: SpawnOptions = {
    cwd: ofDir,
    windowsHide: true,
    ...options,
    // `detached: true` is only needed on POSIX for negative-PID process-group signals;
    // on Windows it creates a separate console group and is unnecessary with `taskkill /T`.
    detached: isWindows ? false : options.detached,
  };

  const tsxCli = findTsxCli(ofDir);
  if (tsxCli) {
    return spawn(process.execPath, [tsxCli, ...scriptAndArgs], normalizedOpts);
  }
  if (isWindows) {
    return spawn("npx.cmd", ["tsx", ...scriptAndArgs], {
      ...normalizedOpts,
      shell: true,
    });
  }
  return spawn("npx", ["tsx", ...scriptAndArgs], normalizedOpts);
}

/**
 * Cleanly terminate a child process and all of its descendants on both Windows and POSIX.
 */
export function killProcessTree(proc: ChildProcess | null | undefined): void {
  if (!proc || proc.pid === undefined) return;
  if (isWindows) {
    try {
      spawnSync("taskkill", ["/pid", String(proc.pid), "/T", "/F"], {
        stdio: "ignore",
        windowsHide: true,
      });
    } catch {
      try {
        proc.kill();
      } catch {
        // already exited
      }
    }
    return;
  }
  try {
    process.kill(-proc.pid, "SIGTERM");
  } catch {
    try {
      proc.kill("SIGTERM");
    } catch {
      // already exited
    }
  }
}
