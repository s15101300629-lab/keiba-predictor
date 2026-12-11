// レースの出走馬の入力の欠け（2026-12-11、依頼者の指示。作業ブランチ）。screen_fetch.sh が保存した API の結果から、
// 馬ごとの過去走・調教・観点ごとの欠けた項目の数と、取得の失敗（warnings）だけを data/ml/race_check/RID.json に書く（元のページは残さない）
import fs from "node:fs";
const rid = process.argv[2];
const root = new URL("../../", import.meta.url).pathname;
const race = JSON.parse(fs.readFileSync(`${root}data/ml/screen_check/race_${rid}.json`, "utf8"));
const feats = JSON.parse(fs.readFileSync(`${root}data/ml/model.json`, "utf8")).features;
const gm = JSON.parse(fs.readFileSync(`${root}scripts/ml/shap_groups_map.json`, "utf8"));
const grp = (f) => gm[f]?.[0] ?? (f.startsWith("crit_") || f.startsWith("trank_") ? "調教" : "調子");
const horses = (race.horses ?? race.results ?? []).map((h) => {
  const p = h.prediction ?? {};
  const miss = {};
  (p.inputRow ?? []).forEach((v, k) => { if (v == null) { const g = grp(feats[k]); miss[g] = (miss[g] ?? 0) + 1; } });
  return { num: h.raceEntry?.horseNumber ?? null, name: h.name, status: h.status, scratched: h.raceEntry?.scratched ?? null,
    priorRuns: p.priorRuns ?? null, overseasRuns: p.overseasRuns ?? null, narRuns: p.narRuns ?? null, training: p.training ?? null,
    top3: p.probability ?? null, win: p.winProbability ?? null, missing: miss, nMissing: Object.values(miss).reduce((a, b) => a + b, 0),
    sourceFailed: h.sourceFailed ?? null };
});
const groupTotal = {};
feats.forEach((f) => { const g = grp(f); groupTotal[g] = (groupTotal[g] ?? 0) + 1; });
const out = { raceId: rid, fetchedAt: new Date().toISOString(), topKeys: Object.keys(race), ok: race.ok, warnings: race.warnings ?? null,
  horseCount: race.horseCount, raceEntryCount: race.raceEntryCount, ml: { status: race.ml?.status, dataUntil: race.ml?.dataUntil, goingAssumed: race.ml?.goingAssumed, bodyWeightAssumed: race.ml?.bodyWeightAssumed },
  groupTotal, horses };
fs.mkdirSync(`${root}data/ml/race_check`, { recursive: true });
fs.writeFileSync(`${root}data/ml/race_check/${rid}.json`, JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify({ ok: out.ok, warnings: out.warnings, n: horses.length, keys: out.topKeys }));
