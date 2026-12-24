// 有馬記念の入力（arima_rows.py の出力）から、枠を回して平均した勝率・連対・3着以内と、馬ごとの観点の順位・主な項目（画面と同じ勝率モデル×T）を出す（調べもの用）
//   npx tsx scripts/probe/arima_shap.ts > data/ml/probe/arima_shap.txt
import { readFileSync, writeFileSync } from "node:fs";
import { treeShap } from "../../app/lib/ml/shap.ts";
import { shapGroupOf, BIG_GROUP_OF, type ShapGroup } from "../../app/lib/ml/shapGroups.ts";
const d = JSON.parse(readFileSync("data/ml/probe/202606050811_rows.json", "utf8"));
const model = JSON.parse(readFileSync(`data/ml/${d.model_dir}/model_win.json`, "utf8"));
const cal = JSON.parse(readFileSync(`data/ml/${d.model_dir}/calibration.json`, "utf8"));
const T = cal.win;
const n = d.horses.length;
const g = d.gate_avg;
const phis: number[][] = d.inputRows.map((row: (number | null)[]) =>
  treeShap(model, Object.fromEntries(model.features.map((f: string, k: number) => [f, row[k] ?? NaN]))).map((x: number) => x * T));
const big: Record<string, number>[] = [], small: Record<string, number>[] = [];
phis.forEach((ph) => {
  const b: Record<string, number> = {}, s: Record<string, number> = {};
  ph.forEach((v, k) => {
    if (k >= model.features.length) return;
    const gr = shapGroupOf(model.features[k]) as ShapGroup | null;
    if (!gr) return;
    s[gr] = (s[gr] ?? 0) + v;
    const B = BIG_GROUP_OF[gr];
    b[B] = (b[B] ?? 0) + v;
  });
  big.push(b); small.push(s);
});
const rank = (arr: Record<string, number>[], gr: string, i: number) => 1 + arr.filter((x) => (x[gr] ?? 0) > (arr[i][gr] ?? 0)).length;
const order = [...Array(n).keys()].sort((a, b) => g.win[b] - g.win[a]);
const mean = g.win.reduce((a: number, b: number) => a + b, 0) / n;
const sd = Math.sqrt(g.win.reduce((a: number, b: number) => a + (b - mean) ** 2, 0) / n);
const out: string[] = [];
out.push("AI順位 馬 勝率 連対 3着内 AIスコア（枠は" + (d.gates_fixed ? "確定" : "16通りの平均") + "）");
order.forEach((i, r) => out.push([r + 1, d.horses[i], (g.win[i] * 100).toFixed(1), (g.top2[i] * 100).toFixed(1), (g.top3[i] * 100).toFixed(1),
  (50 + (10 * (g.win[i] - mean)) / sd).toFixed(1)].join(" ")));
const summary: Record<string, unknown>[] = [];
for (const i of order) {
  out.push(`\n## ${d.horses[i]}`);
  out.push("大きいまとまり: " + Object.keys(big[i]).map((B) => `${B} ${big[i][B].toFixed(3)}（${rank(big, B, i)}/${n}）`).join("、"));
  out.push("細かい観点: " + Object.keys(small[i]).sort((a, b) => small[i][b] - small[i][a]).map((s) => `${s} ${small[i][s].toFixed(3)}（${rank(small, s, i)}/${n}）`).join("、"));
  const idx = model.features.map((_f: string, k: number) => k).sort((a: number, b: number) => phis[i][b] - phis[i][a]);
  const show = (k: number) => `${model.features[k]} ${phis[i][k].toFixed(3)}（値 ${d.inputRows[i][k]}）`;
  out.push("プラスの項目: " + idx.slice(0, 8).map(show).join("、"));
  out.push("マイナスの項目: " + idx.slice(-8).reverse().map(show).join("、"));
  summary.push({ horse: d.horses[i], win: g.win[i], top2: g.top2[i], top3: g.top3[i], big: big[i], small: small[i],
    bigRank: Object.fromEntries(Object.keys(big[i]).map((B) => [B, rank(big, B, i)])),
    smallRank: Object.fromEntries(Object.keys(small[i]).map((s) => [s, rank(small, s, i)])) });
}
console.log(out.join("\n"));
writeFileSync("data/ml/probe/arima_summary.json", JSON.stringify(summary, null, 1));
