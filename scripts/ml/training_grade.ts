// 調教の5段階の切り方を、本番の勝率のモデル（model_win.json、画面の観点と同じ SHAP × T）で決める（2026-12-11、作業ブランチ）。
// training_grade.py が書いた data/ml/cache/tg_sample.*（2024〜2026年の4万行）を読み、調教のデータがある馬の中で S10・A20・B40・C20・D10% に切る
// → data/ml/training_grade.json（cutoffs。段階ごとの3着内率・勝率は本番のモデルが学習した年なので参考）
import fs from "node:fs";
import { treeShap } from "../../app/lib/ml/shap.ts";
import { shapGroupOf } from "../../app/lib/ml/shapGroups.ts";

const root = new URL("../../", import.meta.url).pathname;
// 引数 pre：調教タイムなしの一式（data/ml/pre）の区切りを決める
const dir = root + "data/ml/" + (process.argv[2] ? process.argv[2] + "/" : "");
const model = JSON.parse(fs.readFileSync(dir + "model_win.json", "utf8"));
const T = JSON.parse(fs.readFileSync(dir + "calibration.json", "utf8")).win ?? 1;
const meta = JSON.parse(fs.readFileSync(root + "data/ml/cache/tg_sample.json", "utf8"));
const buf = fs.readFileSync(root + "data/ml/cache/tg_sample.bin");
const X = new Float64Array(buf.buffer, buf.byteOffset, buf.byteLength / 8);
const F = meta.features.length;
const GROUPS = ["調教", "調教師", "馬主・生産者"];
const idxOf = (g: string) => model.features.map((f: string, k: number) => (shapGroupOf(f) === g ? k : -1)).filter((k: number) => k >= 0);
const gIdx = Object.fromEntries(GROUPS.map((g) => [g, idxOf(g)]));
const colOf = Object.fromEntries(meta.features.map((n: string, k: number) => [n, k]));
const vals: Record<string, number[]> = Object.fromEntries(GROUPS.map((g) => [g, []]));
const has: Record<string, boolean[]> = Object.fromEntries(GROUPS.map((g) => [g, []]));
const N = Number(process.env.LIMIT ?? meta.rows);
for (let r = 0; r < N; r++) {
  const row = X.subarray(r * F, (r + 1) * F);
  const feats = Object.fromEntries(meta.features.map((n: string, k: number) => [n, row[k]]));
  const phi = treeShap(model, feats);
  for (const g of GROUPS) {
    vals[g].push(gIdx[g].reduce((a: number, k: number) => a + phi[k] * T, 0));
    has[g].push(g === "調教" ? !Number.isNaN(row[colOf.train_rank]) : gIdx[g].some((k: number) => !Number.isNaN(row[colOf[model.features[k]]])));
  }
  if (r % 5000 === 0) console.error(r);
}
const LABELS = ["S+", "S−", "A+", "A−", "B+", "B−", "C+", "C−", "D+", "D−"];
const shares: [string, number][] = LABELS.map((l, k) => [l, [0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05][k]]);
const groups: Record<string, unknown> = {};
for (const g of GROUPS) {
  const sorted = vals[g].filter((_, i) => has[g][i]).sort((a, b) => a - b);
  const q = (p: number) => sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))))];
  let acc = 0;
  const cutoffs: Record<string, number> = {};
  for (const [k, s] of shares.slice(0, -1)) { acc += s; cutoffs[k] = q(1 - acc); }
  const gradeOf = (v: number) => LABELS.find((l) => l !== "D−" && v >= cutoffs[l]) ?? "D−";
  const stats: Record<string, { n: number; top3: number; win: number }> = {};
  vals[g].forEach((v, i) => {
    const k = has[g][i] ? gradeOf(v) : "－";
    const s = (stats[k] ??= { n: 0, top3: 0, win: 0 });
    s.n++; s.top3 += meta.finish[i] <= 3 ? 1 : 0; s.win += meta.finish[i] === 1 ? 1 : 0;
  });
  for (const s of Object.values(stats)) { s.top3 = Math.round((s.top3 / s.n) * 10000) / 10000; s.win = Math.round((s.win / s.n) * 10000) / 10000; }
  groups[g] = { features: gIdx[g].map((k: number) => model.features[k]), cutoffs, inSampleStats: stats };
}
const out = { note: "調教のまとまり（調教・調教師・馬主生産者）の5段階の切り方（本番の勝率のモデルの観点ごとの SHAP×T の合計。画面の /api/shap の phi と同じ）。2026-12-11", modelTrees: model.trees.length, T, rows: N, shares: Object.fromEntries(shares), groups };
fs.writeFileSync(dir + "training_grade.json", JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify(out));
