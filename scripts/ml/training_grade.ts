// 調教の5段階の切り方を、本番の勝率のモデル（model_win.json、画面の観点と同じ SHAP × T）で決める（2026-12-11、作業ブランチ）。
// training_grade.py が書いた data/ml/cache/tg_sample.*（2024〜2026年の4万行）を読み、調教のデータがある馬の中で S10・A20・B40・C20・D10% に切る
// → data/ml/training_grade.json（cutoffs。段階ごとの3着内率・勝率は本番のモデルが学習した年なので参考）
import fs from "node:fs";
import { treeShap } from "../../app/lib/ml/shap.ts";
import { shapGroupOf } from "../../app/lib/ml/shapGroups.ts";

const root = new URL("../../", import.meta.url).pathname;
const model = JSON.parse(fs.readFileSync(root + "data/ml/model_win.json", "utf8"));
const T = JSON.parse(fs.readFileSync(root + "data/ml/calibration.json", "utf8")).win ?? 1;
const meta = JSON.parse(fs.readFileSync(root + "data/ml/cache/tg_sample.json", "utf8"));
const buf = fs.readFileSync(root + "data/ml/cache/tg_sample.bin");
const X = new Float64Array(buf.buffer, buf.byteOffset, buf.byteLength / 8);
const F = meta.features.length;
const tIdx = model.features.map((f: string, k: number) => (shapGroupOf(f) === "調教" ? k : -1)).filter((k: number) => k >= 0);
const vals: number[] = [], has: boolean[] = [];
const rankCol = meta.features.indexOf("train_rank");
const N = Number(process.env.LIMIT ?? meta.rows);
for (let r = 0; r < N; r++) {
  const row = X.subarray(r * F, (r + 1) * F);
  const feats = Object.fromEntries(meta.features.map((n: string, k: number) => [n, row[k]]));
  const phi = treeShap(model, feats);
  vals.push(tIdx.reduce((a: number, k: number) => a + phi[k] * T, 0));
  has.push(!Number.isNaN(row[rankCol]));
  if (r % 5000 === 0) console.error(r);
}
const shares: [string, number][] = [["S", 0.1], ["A", 0.2], ["B", 0.4], ["C", 0.2], ["D", 0.1]];
const sorted = vals.filter((_, i) => has[i]).sort((a, b) => a - b);
const q = (p: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))))];
let acc = 0;
const cutoffs: Record<string, number> = {};
for (const [g, s] of shares.slice(0, -1)) { acc += s; cutoffs[g] = q(1 - acc); }
const gradeOf = (v: number) => (v >= cutoffs.S ? "S" : v >= cutoffs.A ? "A" : v >= cutoffs.B ? "B" : v >= cutoffs.C ? "C" : "D");
const stats: Record<string, { n: number; top3: number; win: number }> = {};
vals.forEach((v, i) => {
  const g = has[i] ? gradeOf(v) : "－";
  const s = (stats[g] ??= { n: 0, top3: 0, win: 0 });
  s.n++; s.top3 += meta.finish[i] <= 3 ? 1 : 0; s.win += meta.finish[i] === 1 ? 1 : 0;
});
for (const s of Object.values(stats)) { s.top3 = Math.round((s.top3 / s.n) * 10000) / 10000; s.win = Math.round((s.win / s.n) * 10000) / 10000; }
const out = { note: "調教の5段階の切り方（本番の勝率のモデルの『調教』の観点の SHAP×T の合計。画面の /api/shap の phi と同じ）。2026-12-11", modelTrees: model.trees.length, T, rows: meta.rows, features: tIdx.map((k: number) => model.features[k]), cutoffs, shares: Object.fromEntries(shares), inSampleStats: stats };
fs.writeFileSync(root + "data/ml/training_grade.json", JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify(out));
