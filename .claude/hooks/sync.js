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
const people = JSON.parse(read("passbox/people.json") || "{}");
const ident = [sh("git config user.name"), sh("gh api user -q .login")].filter(Boolean).map((x) => x.toLowerCase());
const me = Object.keys(people).find((k) => people[k].some((a) => ident.includes(a.toLowerCase())));
const tasks = fs.existsSync("passbox") ? fs.readdirSync("passbox").filter((f) => /^\d{4}-.*\.md$/.test(f)).map((f) => {
  const fm = {};
  (read("passbox/" + f).split("---")[1] || "").split(/\r?\n/).forEach((l) => { const m = l.match(/^(\w+):\s*([^#]*)/); if (m) fm[m[1]] = m[2].trim(); });
  return { f, ...fm };
}).filter((t) => t.status && t.status !== "done") : [];
const mine = tasks.filter((t) => t.to === me), others = tasks.filter((t) => t.to !== me);
const fmt = (t) => `- [${t.status}] ${t.title} (from ${t.from}, passbox/${t.f})`;
if (mine.length) out.push(`PASSBOX: ${mine.length} open task(s) for ${me}. TELL THE USER AT THE TOP of your first reply and ask which to start:\n${mine.map(fmt).join("\n")}`);
else if (!me && tasks.length) out.push(`PASSBOX (could not tell who you are; add your git user or GitHub login to passbox/people.json):\n${tasks.map(fmt).join("\n")}`);
if (me && others.length) out.push(`Passbox, waiting on others:\n${others.map((t) => fmt(t) + ` -> ${t.to}`).join("\n")}`);
const dec = read("docs/decisions.md").split("\n").filter((l) => /^\d+\./.test(l));
if (dec.length) out.push(`Latest decision: ${dec[dec.length - 1].slice(0, 160)}`);
out.push("Rules: read CLAUDE.md; append new decisions to docs/decisions.md; update roadmap/LANES.md status; commit and push at the end.");
console.log(out.join("\n\n"));
