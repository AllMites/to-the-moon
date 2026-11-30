// Sync hooks for the two-person repo. `node sync.js start` (SessionStart) / `node sync.js stop` (Stop).
// start: fast-forward pull when safe, then print a brief for Claude. stop: warn about unsaved or unpushed work.
const { execSync } = require("child_process");
const fs = require("fs");
const sh = (c) => { try { return execSync(c, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"], timeout: 15000 }).trim(); } catch { return null; } };
const read = (p) => (fs.existsSync(p) ? fs.readFileSync(p, "utf8") : "");

if (process.argv[2] === "stop") {
  const dirty = sh("git status --porcelain") || "";
  const branch = sh("git rev-parse --abbrev-ref HEAD");
  const ahead = sh("git rev-list --count @{u}..HEAD");
  const msgs = [];
  if (dirty) msgs.push(`${dirty.split("\n").length} uncommitted file(s)`);
  if (ahead === null) msgs.push(`branch ${branch} has no upstream (not pushed)`);
  else if (Number(ahead) > 0) msgs.push(`${ahead} unpushed commit(s)`);
  if (msgs.length) console.log(JSON.stringify({ systemMessage: `Sync: ${msgs.join(", ")} on ${branch}. Commit and push before you leave so the other Claude sees it.` }));
  process.exit(0);
}

const out = [];
const branch = sh("git rev-parse --abbrev-ref HEAD") || "?";
const hasRemote = !!sh("git remote");
if (hasRemote) {
  sh("git fetch --quiet");
  const dirty = sh("git status --porcelain");
  const behind = Number(sh("git rev-list --count HEAD..@{u}") || 0);
  if (behind > 0 && !dirty) { sh("git pull --ff-only --quiet"); out.push(`Pulled ${behind} new commit(s) on ${branch}.`); }
  else if (behind > 0) out.push(`WARNING: ${behind} new commit(s) upstream but you have local changes. Commit, then pull.`);
  const log = sh("git log -5 --format=%an:%s");
  if (log) out.push(`Recent commits (author:subject):\n${log}`);
} else out.push("No git remote yet: the other person cannot see this work.");
if (branch === "main") out.push("You are on main. Joseph: make a branch first (`joseph/<topic>`). Daniel's Claude only merges finished lanes here.");

const lanes = read("roadmap/LANES.md").split("## Status")[1];
if (lanes) out.push(`Lane status (roadmap/LANES.md):${lanes.trimEnd()}`);
const human = read("roadmap/HUMAN.md").split("\n").filter((l) => /^\d+\./.test(l)).map((l) => l.slice(0, 110));
if (human.length) out.push(`Human tasks (roadmap/HUMAN.md):\n${human.join("\n")}`);
const dec = read("docs/decisions.md").split("\n").filter((l) => /^\d+\./.test(l));
if (dec.length) out.push(`Latest decision: ${dec[dec.length - 1].slice(0, 160)}`);
out.push("Rules: read CLAUDE.md; append new decisions to docs/decisions.md; update roadmap/LANES.md status; commit and push at the end.");
console.log(out.join("\n\n"));
