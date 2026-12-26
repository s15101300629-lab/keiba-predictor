// 有馬記念：馬ごとに、観点の寄与（勝率・3着以内のモデルの SHAP、対数オッズ）と、会員向けでない項目の主な寄与を出す（調べもの用。2026-12-26）
//   python scripts/probe/arima_why.py && npx tsx scripts/probe/arima_why.ts   -> data/ml/probe/arima_why.json
import { readFileSync, writeFileSync } from "node:fs";
import { treeShap } from "../../app/lib/ml/shap.ts";
import { shapGroupOf } from "../../app/lib/ml/shapGroups.ts";
const input = JSON.parse(readFileSync("data/ml/cache/arima_why_in.json", "utf8"));
const out: Record<string, unknown> = {};
for (const going of Object.keys(input)) for (const [kind, file] of [["win", "model_win"], ["top3", "model"]]) {
  const d = input[going];
  const model = JSON.parse(readFileSync(`data/ml/${file}.json`, "utf8"));
  out[`${going}_${kind}`] = d.horses.map((horse: string, i: number) => {
    const phi = treeShap(model, Object.fromEntries(model.features.map((f: string, k: number) => [f, d.inputRows[i][d.features.indexOf(f)] ?? NaN])));
    const groups: Record<string, number> = {};
    model.features.forEach((f: string, k: number) => { const g = String(shapGroupOf(f)); groups[g] = (groups[g] ?? 0) + phi[k]; });
    const items = model.features.map((f: string, k: number) => [f, phi[k]] as [string, number]).filter(([f]: [string, number]) => !/^(tt_|cm_)/.test(f))
      .sort((a: [string, number], b: [string, number]) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 25);
    return { horse, umaban: d.umaban[i], groups, items };
  });
}
writeFileSync("data/ml/probe/arima_why.json", JSON.stringify(out, (_, v) => (typeof v === "number" ? Math.round(v * 1000) / 1000 : v), 1));
