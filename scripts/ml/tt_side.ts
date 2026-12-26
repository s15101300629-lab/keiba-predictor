// コミットするファイル（parity.json・model_longshot.json の parity・day_check/inputs）から抜いた会員向けの列（調教タイム tt_*・厩舎コメントの印 cm_*）を、
// 暗号化した data/ml/tt_side/名前.json.gz.enc から読む（作るのは secret_files.py の write_side）。
// 中身は「race_id-馬番」→ MEMBER_FEATURES の並びの値。ファイルか鍵がなければ null
import { existsSync, readFileSync } from "node:fs";
import { decryptJson } from "../../app/lib/ml/secret.ts";
import { MEMBER_FEATURES } from "../../app/lib/ml/training.ts";

export type Side = Record<string, (number | null)[]>;
export function loadSide(name: string): Side | null {
  const path = new URL(`../../data/ml/tt_side/${name}.json.gz.enc`, import.meta.url);
  const key = process.env.TRAINING_TIMES_KEY?.trim();
  return key && existsSync(path) ? decryptJson<Side>(readFileSync(path), key) : null;
}
export const sideOf = (side: Side, raceId: string, umaban: number): Record<string, number | null> => {
  const v = side[`${raceId}-${umaban}`];
  if (!v) throw new Error(`調教タイムの列がない：${raceId}-${umaban}`);
  return Object.fromEntries(MEMBER_FEATURES.map((c, k) => [c, v[k] ?? null]));
};
