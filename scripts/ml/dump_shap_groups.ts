import { shapGroupOf, BIG_GROUP_OF } from "/home/user/keiba-predictor/app/lib/ml/shapGroups.ts";
import fs from "node:fs";
const F = JSON.parse(fs.readFileSync("/home/user/keiba-predictor/data/ml/model.json", "utf8")).features as string[];
const out: Record<string, [string|null, string|null]> = {};
for (const f of F) { const g = shapGroupOf(f); out[f] = [g, g ? (BIG_GROUP_OF as any)[g] : null]; }
console.log(JSON.stringify(out));
