// 印の決め方の一致テスト（2026-12-06）：scripts/ml/backtest_marks.py の assign が付けた印（data/ml/parity_marks.json）と、
// app/lib/marks.ts の assignAiMarks が同じ入力で付ける印・割高・推奨が全頭そろうか。
//   npx tsx scripts/ml/parity_marks.ts
// 例は 2026年の最初の 400レース（前年までで学習したモデル）と、そのうち 100レースの確率を 0.02 刻みに丸めた例（同じ確率の扱い）
import { readFileSync } from "node:fs";
import path from "node:path";
import { assignAiMarks, EXPENSIVE, MIDDLE_POP, STAR, STAR_MIN_POP } from "@/app/lib/marks";

type H = { num: number; win: number; top3: number; ratio: number; odds: number; pop: number; star: number; mark: string; ex: boolean; rec: string };
const data = JSON.parse(readFileSync(path.resolve(__dirname, "../../data/ml/parity_marks.json"), "utf8")) as {
  expensive: number; star: number; star_min_pop: number; middle_pop: number[]; races: { race_id: string; horses: H[] }[] };
if (data.expensive !== EXPENSIVE || data.star !== STAR || data.star_min_pop !== STAR_MIN_POP || data.middle_pop.join() !== MIDDLE_POP.join()) {
  console.log("しきい値が違う", data, { EXPENSIVE, STAR, STAR_MIN_POP, MIDDLE_POP });
  process.exit(1);
}
let horses = 0, bad = 0;
for (const r of data.races) {
  const marks = assignAiMarks(r.horses.map((h) => ({ id: String(h.num), num: h.num, win: h.win, top3: h.top3, ratio: h.ratio, odds: h.odds,
    popularity: h.pop, longshot: h.star })), { ai: 1, market: 1 });
  for (const h of r.horses) {
    horses++;
    const m = marks.get(String(h.num));
    const got = [m?.mark ?? "無印", !!m?.expensive, m?.recommend ?? ""].join("|");
    const want = [h.mark, h.ex, h.rec].join("|");
    if (got !== want) { bad++; if (bad <= 10) console.log("違う", r.race_id, h.num, "TS", got, "Python", want); }
  }
}
console.log(`印の一致テスト：${data.races.length}レース・${horses}頭、違う馬 ${bad}頭`);
if (bad || !horses) process.exit(1);
