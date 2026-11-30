// Copy the Python sources the browser worker needs into web/public/py/.
//
// Two trees end up under web/public/py/:
//
//   tsunami/...   the standalone modeling package (src/tsunami), copied
//                 verbatim -- the SAME code the notebooks and tests use;
//   *.py          the app's simulation bridge (web/py), which orchestrates
//                 the model for the UI but contains no modeling itself.
//
// plus manifest.json listing every file, which the worker fetches and
// writes into the Pyodide virtual filesystem.  Run automatically before
// dev/build ("predev"/"prebuild"); the output is a build artifact and is
// git-ignored.
import { cpSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repoRoot = resolve(webRoot, "..");
const outRoot = join(webRoot, "public", "py");

/** Recursively collect .py files under `dir`, as paths relative to `rel`. */
function pyFiles(dir, rel) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) {
      if (entry === "__pycache__") continue;
      out.push(...pyFiles(full, rel));
    } else if (entry.endsWith(".py")) {
      out.push(relative(rel, full));
    }
  }
  return out;
}

rmSync(outRoot, { recursive: true, force: true });
mkdirSync(outRoot, { recursive: true });

// 1) The modeling package, byte-for-byte from src/tsunami.
cpSync(join(repoRoot, "src", "tsunami"), join(outRoot, "tsunami"), {
  recursive: true,
  filter: (src) => !src.includes("__pycache__"),
});

// 2) The app's bridge modules.
cpSync(join(webRoot, "py"), outRoot, { recursive: true });

const files = pyFiles(outRoot, outRoot).sort();
writeFileSync(
  join(outRoot, "manifest.json"),
  JSON.stringify({ files }, null, 2) + "\n",
);
console.log(`copy-python: ${files.length} modules in public/py/`);
for (const f of files) {
  if (!f.startsWith("tsunami" + "/")) console.log(`  bridge: ${f}`);
}
