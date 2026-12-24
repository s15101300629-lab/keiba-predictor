// 調教タイムの特徴量の一致テスト（parity_training.py の出力と app/lib/ml/training.ts を比べる）
import { readFileSync } from "node:fs";
import path from "node:path";
import { TT_FEATURES, trainingFeatures, type TrainingHorse, type TrainingState } from "../../app/lib/ml/training.ts";

type Day = { date: string; state: TrainingState; races: { race_id: string; horses: TrainingHorse[]; features: Record<string, Record<string, number | null>> }[] };
const days = JSON.parse(readFileSync(path.join(import.meta.dirname, "../../data/ml/cache/parity_training.json"), "utf8")) as Day[];
let rows = 0, values = 0, failures = 0, worst = 0;
for (const day of days) {
  for (const race of day.races) {
    const got = trainingFeatures(day.state, race.horses, day.date);
    if (got.size !== Object.keys(race.features).length) { failures++; console.log(`${race.race_id} 頭数が違う`); }
    for (const [umaban, expected] of Object.entries(race.features)) {
      rows++;
      for (const name of TT_FEATURES) {
        const a = got.get(Number(umaban))?.[name] ?? NaN;
        const e = expected[name];
        if (e !== null) values++;
        const same = e === null ? Number.isNaN(a) : Math.abs(a - e) <= 1e-9;
        if (!same) { failures++; if (failures <= 20) console.log(`${race.race_id} ${umaban} ${name}: python=${e} ts=${a}`); }
        else if (e !== null) worst = Math.max(worst, Math.abs(a - e));
      }
    }
  }
}
console.log(`${rows}頭 ${values}個の値、ずれ ${failures}件、最大の差 ${worst}`);
if (failures || !rows) process.exit(1);
