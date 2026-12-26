// 有馬記念（芝2500m）の血統の特徴量を、馬場（良・稍重・重）ごとに計算する（調べもの用）。
//   npx tsx scripts/probe/arima_pedigree.ts 馬ID,馬ID,… 良,稍重,重 出力.json   -> {馬場: {馬ID: {ped_*・pb_*}}}
// 計算は scripts/ml/pedigree_all_features.ts と同じ（産駒成績はレースの前年まで）
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { PEDIGREE_ALL_FEATURES, PEDIGREE_SOURCES, pedigreeModelValues, stallionRecord, type StallionRaw } from "@/app/lib/pedigree";
import type { CompactPedigree } from "../ml/collect_all_pedigree";

const PED = path.resolve(__dirname, "../../data/pedigree");
const horses = JSON.parse(readFileSync(path.join(PED, "all/horses.json"), "utf8")) as Record<string, CompactPedigree | null>;
const stallions = JSON.parse(readFileSync(path.join(PED, "stallions.json"), "utf8")) as Record<string, StallionRaw>;
const [ids, goings, output] = process.argv.slice(2);
const YEAR = 2025;

const records = (id: string, year: number) => PEDIGREE_SOURCES.map((s) => {
  const parent = horses[id]?.[s.position as "F" | "MF" | "MMF"]?.[0];
  return parent && stallions[parent] ? stallionRecord(stallions[parent], s.role as "sire" | "damsire", year) : null;
});
const out = Object.fromEntries(goings.split(",").map((going) => [going, Object.fromEntries(ids.split(",").map((id) => {
  const v = pedigreeModelValues(records(id, YEAR), "芝", 2500, going, records(id, YEAR - 3));
  return [id, Object.fromEntries(PEDIGREE_ALL_FEATURES.map((k) => [k, v[k] ?? null]))];
}))]));
writeFileSync(output, JSON.stringify(out));
