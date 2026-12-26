// 厩舎コメントの印の特徴量の一致テスト（parity_comment.py の出力と app/lib/ml/comment.ts を比べる）
import { readFileSync } from "node:fs";
import path from "node:path";
import { commentFeatures, type CommentMark, type CommentState } from "../../app/lib/ml/comment.ts";
import { CM_FEATURES } from "../../app/lib/ml/training.ts";

type Day = { date: string; state: CommentState; races: { race_id: string; horses: CommentMark[]; runners: number[]; features: Record<string, Record<string, number | null>> }[] };
const days = JSON.parse(readFileSync(path.join(import.meta.dirname, "../../data/ml/cache/parity_comment.json"), "utf8")) as Day[];
let rows = 0, values = 0, failures = 0, worst = 0;
for (const day of days) for (const race of day.races) {
  const got = commentFeatures(day.state, race.horses, race.runners);
  if (got.size !== Object.keys(race.features).length) { failures++; console.log(`${race.race_id} 頭数が違う`); }
  for (const [umaban, expected] of Object.entries(race.features)) {
    rows++;
    for (const name of CM_FEATURES) {
      const a = got.get(Number(umaban))?.[name] ?? NaN, e = expected[name];
      if (e !== null) values++;
      if (!(e === null ? Number.isNaN(a) : Math.abs(a - e) <= 1e-9)) { failures++; if (failures <= 20) console.log(`${race.race_id} ${umaban} ${name} がずれ`); }
      else if (e !== null) worst = Math.max(worst, Math.abs(a - e));
    }
  }
}
console.log(`${rows}頭 ${values}個の値、ずれ ${failures}件、最大の差 ${worst}`);
if (failures || !values) process.exit(1);
