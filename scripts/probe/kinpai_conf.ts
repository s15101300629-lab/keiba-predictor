import { readFileSync } from "node:fs";
import { planMarks, planBets, raceConfidence } from "../../app/lib/raceBets";
for (const f of process.argv.slice(2)) {
  const d = JSON.parse(readFileSync(f, "utf8"));
  const ph = d.results.filter((h: any) => h.prediction).map((h: any, i: number) => ({ id: h.horseId, num: i + 1, top3: h.prediction.probability, baseWin: h.prediction.baseWinProbability }));
  const mk = planMarks(ph, null, null, null, new Map(), d.ml.valueModel?.win ?? null);
  const c = raceConfidence(ph, mk, planBets(ph, mk, new Map(), null, null));
  const name = new Map(d.results.map((h: any) => [h.horseId, h.name]));
  const ps = [...ph].sort((a, b) => b.top3 - a.top3);
  console.log(f, ph.length, c, d.ml.pace);
  console.log(ph.filter((h: any) => mk.get(h.id)).map((h: any) => `${mk.get(h.id)!.mark}${mk.get(h.id)!.recommend ?? ""} ${name.get(h.id)}`).join(" / "));
  console.log(ps.map((h: any) => `${name.get(h.id)} ${(100 * h.top3).toFixed(1)}/${(100 * d.results.find((r: any) => r.horseId === h.id).prediction.winProbability).toFixed(1)}`).join(", "));
}
