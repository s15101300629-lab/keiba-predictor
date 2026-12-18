// 血統の S〜D の区切りを決める（2026-12-18、依頼者の指示。5段階を出走馬全体の割合で：S10・A20・B40・C20・D10%）。
// 2026年の平地の全出走馬（data/pedigree/all の父・母父・母母父 × data/pedigree/stallions.json の前年までの成績）で、
// 画面と同じ計算（app/lib/pedigree.ts の pedigreeAptitudes → app/lib/pedigreeText.ts の bloodlineValues）の値を並べて切る。
// 30走未満の値は入れない。芝・ダート別。→ data/ml/pedigree_grade.json
// 実行：npx tsx scripts/ml/pedigree_grade.ts
import fs from "node:fs";
import { PEDIGREE_SOURCES, pedigreeAptitudes, stallionRecord, type StallionRecord } from "../../app/lib/pedigree.ts";
import { bloodlineValues, type BloodKey } from "../../app/lib/pedigreeText.ts";
import { JUDGE_MIN_STARTS } from "../../app/lib/ml/featureText.ts";

const root = new URL("../../", import.meta.url).pathname;
const YEAR = Number(process.env.YEAR ?? 2026);
const read = (p: string) => JSON.parse(fs.readFileSync(root + p, "utf8"));
const horses = read("data/pedigree/all/horses.json") as Record<string, Record<string, [string, string] | string>>;
const raceHorses = read("data/pedigree/all/race_horses.json") as Record<string, Record<string, string>>;
const stallions = read("data/pedigree/stallions.json");
const races: Record<string, { surface: string; distance: number; going: string }> = {};
for (const f of fs.readdirSync(root + `data/jra-seiseki/json/${YEAR}`)) {
  for (const r of read(`data/jra-seiseki/json/${YEAR}/${f}`).races) races[String(r.race_id)] = r;
}
const recCache = new Map<string, StallionRecord | null>();
const rec = (id: string | undefined, role: "sire" | "damsire") => {
  if (!id) return null;
  const k = id + role;
  if (!recCache.has(k)) recCache.set(k, stallions[id] ? stallionRecord(structuredClone(stallions[id]), role, YEAR - 1) : null);
  return recCache.get(k)!;
};
const KEYS: BloodKey[] = ["surface", "heavy", "dist"];
const vals: Record<string, Record<BloodKey, number[]>> = {};
const total: Record<string, number> = {};
let nRaces = 0;
for (const [rid, map] of Object.entries(raceHorses)) {
  const r = races[rid];
  if (!rid.startsWith(String(YEAR)) || !r || (r.surface !== "芝" && r.surface !== "ダート")) continue;
  const ids = Object.values(map);
  const records = ids.map((h) => PEDIGREE_SOURCES.map((s) => {
    const p = horses[h]?.[s.position];
    return rec(Array.isArray(p) ? p[0] : undefined, s.role);
  }));
  const apts = pedigreeAptitudes(records, r.surface, r.distance, r.going);
  nRaces++;
  const v = (vals[r.surface] ??= { surface: [], heavy: [], dist: [] });
  for (const apt of apts) {
    total[r.surface] = (total[r.surface] ?? 0) + 1;
    if (!apt.sources.length) continue;
    const b = bloodlineValues(apt, r.surface);
    for (const k of KEYS) { const x = b[k]; if (x && x.n >= JUDGE_MIN_STARTS && Number.isFinite(x.ratio)) v[k].push(x.ratio); }
  }
}
const q = (s: number[], p: number) => s[Math.min(s.length - 1, Math.max(0, Math.floor(p * (s.length - 1))))];
const r4 = (x: number) => Math.round(x * 10000) / 10000;
const cuts: Record<string, unknown> = {}; const counts: Record<string, unknown> = {};
for (const [sf, v] of Object.entries(vals)) {
  cuts[sf] = {}; counts[sf] = { runners: total[sf] };
  for (const k of KEYS) {
    const s = [...v[k]].sort((a, b) => a - b);
    (cuts[sf] as Record<string, unknown>)[k] = { S: r4(q(s, 0.9)), A: r4(q(s, 0.7)), B: r4(q(s, 0.3)), C: r4(q(s, 0.1)) };
    (counts[sf] as Record<string, unknown>)[k] = s.length;
  }
}
const out = { note: `血統の S〜D の区切り（${YEAR}年の平地の全出走馬、前年までの産駒成績。S10・A20・B40・C20・D10%。30走未満は除く）。scripts/ml/pedigree_grade.ts。2026-12-18`, year: YEAR, races: nRaces, counts, cuts };
fs.writeFileSync(root + "data/ml/pedigree_grade.json", JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify(out, null, 1));
