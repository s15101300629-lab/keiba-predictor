// 金杯 2027：netkeiba の単勝オッズ（発売前は予想オッズ）を入れて、画面と同じ計算で印・荒れ具合を出す
//   npx tsx scripts/probe/kinpai_marks.ts オッズ.json api.json…   （オッズ.json は api_get_jra_odds の返り値）
import { readFileSync } from "node:fs";
import { planMarks, planBets, raceConfidence, horseOddsOf } from "../../app/lib/raceBets";
import { valueLabels } from "../../app/lib/market";
import { longshotRatios } from "../../app/lib/longshot";
const [, , oddsPath, ...files] = process.argv;
const raw = JSON.parse(readFileSync(oddsPath, "utf8"));
const win: any = Object.fromEntries(Object.entries(raw.data.odds["1"]).map(([k, v]: any) => [String(Number(k)), { min: Number(v[0]), max: null }]));
const odds: any = { win, place: {}, umaren: {}, wide: {}, trio: {}, trifecta: {} };
const star = JSON.parse(readFileSync("data/ml/pre/model_longshot.json", "utf8"));
console.log(raw.status, raw.data.official_datetime);
for (const f of files) {
  const d = JSON.parse(readFileSync(f, "utf8"));
  const key = (h: any) => h.raceEntry.horseNumber ?? h.raceEntry.oddsKey;
  const hs = d.results.filter((h: any) => h.prediction);
  const ph = hs.map((h: any) => ({ id: h.horseId, num: key(h), top3: h.prediction.probability, baseWin: h.prediction.baseWinProbability }));
  const ho = horseOddsOf(ph, odds);
  const values = valueLabels(new Map(hs.map((h: any) => [key(h), h.prediction.baseProbability])), win, d.ml.valueModel);
  const rows = hs.map((h: any) => ({ n: key(h), x: h.prediction.inputRow, top3: h.prediction.baseProbability, win: h.prediction.baseWinProbability }));
  if (rows[0].x.length !== star.features.length - 6) throw new Error(`☆の項目数が合わない ${rows[0].x.length} ${star.features.length}`);
  const ls = longshotRatios(star, rows, new Map(Object.entries(win).map(([k, v]: any) => [Number(k), v.min])));
  const mk = planMarks(ph, odds, values, new Map([...ls].map(([n, v]) => [n, v.ratio])), ho, d.ml.valueModel.win);
  const plans = planBets(ph, mk, ho, odds, values);
  const c = raceConfidence(ph, mk, plans);
  console.log("\n" + f, d.raceConditions.going, d.ml.goingSource, d.warnings, c, "合わせた確率", plans.usedCombined);
  // 1〜3番人気が全部4着以下（ハービル）
  const p = plans.p.map((v) => v / plans.p.reduce((a, b) => a + b, 0));
  const out = ph.map((h: any) => ho.get(h.id)!.popularity! > 3);
  let q = 0;
  for (let i = 0; i < p.length; i++) for (let j = 0; j < p.length; j++) for (let k = 0; k < p.length; k++)
    if (i !== j && j !== k && i !== k && out[i] && out[j] && out[k]) q += p[i] * p[j] / (1 - p[i]) * p[k] / (1 - p[i] - p[j]);
  console.log("1〜3番人気が全部4着以下", q.toFixed(3));
  for (const h of [...hs].sort((a: any, b: any) => ho.get(a.horseId)!.popularity! - ho.get(b.horseId)!.popularity!)) {
    const o = ho.get(h.horseId)!, m = mk.get(h.horseId), v = values!.get(key(h))!, l = ls.get(key(h));
    console.log(o.popularity, h.name, o.win, m ? m.mark + (m.expensive ? "割高" : "") + (m.recommend ?? "") : "-", `勝${(100 * h.prediction.winProbability).toFixed(1)} 3着内${(100 * h.prediction.probability).toFixed(1)} 合${(100 * v.combined).toFixed(1)} 倍率${v.ratio.toFixed(2)} ☆倍率${l ? l.ratio.toFixed(2) : "-"}`);
  }
}
