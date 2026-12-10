/**
 * Idempotently patches `vendor/OpenFrontIO` with an opt-in `isFrontWarsRules()` toggle
 * (active ONLY when FRONTWARS_RULES=1 or globalThis.__FRONTWARS_RULES__=true).
 * Leaves default upstream OpenFrontIO behavior 100% untouched for parity tests.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");

const configPath = path.join(repoRoot, "vendor/OpenFrontIO/packages/engine-lib/src/configuration/Config.ts");
const engineConfigPath = path.join(repoRoot, "vendor/OpenFrontIO/packages/engine/src/configuration/EngineConfig.ts");

function patchFile(filePath: string, replacements: Array<[string, string]>): boolean {
  const raw = fs.readFileSync(filePath, "utf8");
  const eol = raw.includes("\r\n") ? "\r\n" : "\n";
  let content = eol === "\r\n" ? raw.replace(/\r\n/g, "\n") : raw;
  if (content.includes("isFrontWarsRules")) {
    return false;
  }
  for (const [target, replacement] of replacements) {
    if (!content.includes(target)) {
      throw new Error(`Patch target not found in ${filePath}:\n${target}`);
    }
    content = content.replace(target, replacement);
  }
  const output = eol === "\r\n" ? content.replace(/\n/g, "\r\n") : content;
  fs.writeFileSync(filePath, output, "utf8");
  return true;
}

const changedA = patchFile(configPath, [
  [
    `const PERCENT_TILES_OWNED_TO_WIN = 80;`,
    `const PERCENT_TILES_OWNED_TO_WIN = 80;

/** Opt-in FrontWars.io ruleset toggle (enabled only when FRONTWARS_RULES=1 or window.__FRONTWARS_RULES__=true). */
export function isFrontWarsRules(): boolean {
  const g = globalThis as {
    __FRONTWARS_RULES__?: boolean;
    process?: { env?: Record<string, string | undefined> };
  };
  return Boolean(
    g.__FRONTWARS_RULES__ || g.process?.env?.FRONTWARS_RULES === "1",
  );
}`,
  ],
  [
    `  SAMCooldown(): number {\n    return 90;\n  }\n  SiloCooldown(): number {\n    return 90;\n  }`,
    `  SAMCooldown(): number {\n    return isFrontWarsRules() ? 75 : 90;\n  }\n  SiloCooldown(): number {\n    return isFrontWarsRules() ? 75 : 90;\n  }`,
  ],
  [
    `  trainStationMaxRange(): number {\n    return 110;\n  }`,
    `  trainStationMaxRange(): number {\n    return isFrontWarsRules() ? 80 : 110;\n  }`,
  ],
  [
    `      case UnitType.Port:\n        info = {\n          constructionDuration: this.instantBuild() ? 0 : 5 * 10,\n          upgradable: true,\n        };\n        break;`,
    `      case UnitType.Port:\n        info = {\n          constructionDuration: this.instantBuild()\n            ? 0\n            : (isFrontWarsRules() ? 2 : 5) * 10,\n          upgradable: true,\n        };\n        break;`,
  ],
  [
    `  percentageTilesOwnedToWinTenths(elapsedGameSeconds: number): number {\n    const base =\n      this._gameConfig.winThresholdTenths ?? PERCENT_TILES_OWNED_TO_WIN * 10;`,
    `  percentageTilesOwnedToWinTenths(elapsedGameSeconds: number): number {\n    const defaultPct = isFrontWarsRules() ? 72 : PERCENT_TILES_OWNED_TO_WIN;\n    const base = this._gameConfig.winThresholdTenths ?? defaultPct * 10;`,
  ],
  [
    `  samRange(level: number): number {\n    // rational growth function (level 1 = 70, level 5 just above hydro range, asymptotically approaches 150)\n    return this.maxSamRange() - 480 / (level + 5);\n  }`,
    `  samRange(level: number): number {\n    if (isFrontWarsRules()) {\n      return 70;\n    }\n    // rational growth function (level 1 = 70, level 5 just above hydro range, asymptotically approaches 150)\n    return this.maxSamRange() - 480 / (level + 5);\n  }`,
  ],
]);

const changedB = patchFile(engineConfigPath, [
  [
    `import { Config } from "@openfront/engine-lib/configuration/Config";`,
    `import { Config, isFrontWarsRules } from "@openfront/engine-lib/configuration/Config";`,
  ],
  [
    `      case UnitType.Port:\n        return this.costWrapper(\n          (numUnits: number) => Math.min(1_000_000, pow2(numUnits) * 125_000),\n          UnitType.Port,\n          UnitType.Factory,\n        );`,
    `      case UnitType.Port:\n        return isFrontWarsRules()\n          ? this.costWrapper(\n              (numUnits: number) => Math.min(1_000_000, pow2(numUnits) * 125_000),\n              UnitType.Port,\n            )\n          : this.costWrapper(\n              (numUnits: number) => Math.min(1_000_000, pow2(numUnits) * 125_000),\n              UnitType.Port,\n              UnitType.Factory,\n            );`,
  ],
  [
    `          return MIRV_BASE_COST + BigInt(game.mirvsLaunched()) * 15_000_000n;`,
    `          if (isFrontWarsRules()) {\n            return 35_000_000n;\n          }\n          return MIRV_BASE_COST + BigInt(game.mirvsLaunched()) * 15_000_000n;`,
  ],
  [
    `      case UnitType.Factory:\n        return this.costWrapper(\n          (numUnits: number) => Math.min(1_000_000, pow2(numUnits) * 125_000),\n          UnitType.Factory,\n          UnitType.Port,\n        );`,
    `      case UnitType.Factory:\n        return isFrontWarsRules()\n          ? this.costWrapper(\n              (numUnits: number) => Math.min(1_000_000, pow2(numUnits) * 125_000),\n              UnitType.Factory,\n            )\n          : this.costWrapper(\n              (numUnits: number) => Math.min(1_000_000, pow2(numUnits) * 125_000),\n              UnitType.Factory,\n              UnitType.Port,\n            );`,
  ],
]);

if (changedA || changedB) {
  console.log("[frontwars-rules] Applied FrontWars opt-in ruleset patch to vendor/OpenFrontIO.");
} else {
  console.log("[frontwars-rules] Already applied.");
}
