// 観点の配点（満点）を決める（2026-12-02、依頼者の指示）。
//   npx tsx scripts/ml/score_alloc.ts            # data/ml/parity.json のレース（本番のモデルの入力）で計算して表示する
// 観点のスコア ＝ 配点の半分 ＋ その観点の点（AIスコアへの影響。全部足すと AIスコア − 50）。全観点のスコアを足すと AIスコアになる。
// 配点は、その観点の点が出走馬の中でどれだけ散らばるか（レースごとの標準偏差の平均）に比例させ、合計 100 にする（大きく効く観点ほど配点が大きい）。
// まとまりの中の細かい観点も同じ決め方で、まとまりの配点を分ける。結果は app/lib/ml/shapGroups.ts の SCORE_ALLOC に書き写す。
import { readFileSync } from "node:fs";
import path from "node:path";
import { predictProbability, normalizeSum, type Model } from "../../app/lib/ml/model.ts";
import { treeShap } from "../../app/lib/ml/shap.ts";
import { BIG_GROUP_OF, BIG_GROUPS, groupPoints, HIDDEN_GROUPS, scorePoints, SHAP_GROUPS } from "../../app/lib/ml/shapGroups.ts";

const ROOT = process.cwd(); // リポジトリの一番上で動かす
const model = JSON.parse(readFileSync(path.join(ROOT, "data/ml/model_win.json"), "utf8")) as Model;
const T = (JSON.parse(readFileSync(path.join(ROOT, "data/ml/calibration.json"), "utf8")) as { win?: number }).win ?? 1;
const rows = JSON.parse(readFileSync(path.join(ROOT, "data/ml/parity.json"), "utf8")) as { race_id: string; features: Record<string, number | null> }[];

const byRace = new Map<string, Record<string, number>[]>();
for (const r of rows) {
  const f = Object.fromEntries(Object.entries(r.features).map(([k, v]) => [k, v == null ? NaN : v]));
  byRace.set(r.race_id, [...(byRace.get(r.race_id) ?? []), f]);
}

const OTHER = "その他";
const keyOf = (g: string) => (HIDDEN_GROUPS.includes(g) ? OTHER : BIG_GROUP_OF[g as never] ?? OTHER);
const sdSum = new Map<string, number>();
let nRaces = 0;
for (const feats of byRace.values()) {
  if (feats.length < 5) continue;
  const raw = feats.map((f) => predictProbability(model, f));
  const cal = raw.map((p) => 1 / (1 + Math.exp(-T * Math.log(p / (1 - p)))));
  const probs = normalizeSum(cal, 1);
  const phis = feats.map((f) => treeShap(model, f).map((x) => x * T));
  const pts = scorePoints(phis, probs);
  const per = feats.map((_, i) => {
    const m = new Map<string, number>();
    for (const g of groupPoints(model.features, phis[i], pts[i])) {
      m.set("big:" + keyOf(g.group), (m.get("big:" + keyOf(g.group)) ?? 0) + g.points);
      m.set("sub:" + g.group, (m.get("sub:" + g.group) ?? 0) + g.points);
    }
    return m;
  });
  const keys = new Set(per.flatMap((m) => [...m.keys()]));
  for (const k of keys) {
    const xs = per.map((m) => m.get(k) ?? 0);
    const mean = xs.reduce((a, x) => a + x, 0) / xs.length;
    sdSum.set(k, (sdSum.get(k) ?? 0) + Math.sqrt(xs.reduce((a, x) => a + (x - mean) ** 2, 0) / xs.length));
  }
  nRaces++;
}
const s = (k: string) => (sdSum.get(k) ?? 0) / nRaces;
const bigs = [...BIG_GROUPS, OTHER];
const totalS = bigs.reduce((a, b) => a + s("big:" + b), 0);
const big: Record<string, number> = {};
for (const b of bigs) big[b] = Math.round((100 * s("big:" + b)) / totalS * 10) / 10;
const sub: Record<string, number> = {};
for (const b of bigs) {
  const subs = SHAP_GROUPS.filter((g) => keyOf(g) === b);
  const t = subs.reduce((a, g) => a + s("sub:" + g), 0);
  for (const g of subs) sub[g] = t > 0 ? Math.round((big[b] * s("sub:" + g)) / t * 10) / 10 : 0;
}
console.log(JSON.stringify({ races: nRaces, sd: Object.fromEntries([...sdSum.keys()].map((k) => [k, Math.round(s(k) * 100) / 100])), big, sub }, null, 1));
