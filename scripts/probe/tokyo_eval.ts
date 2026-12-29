// tokyo_daishoten.ts の出力から、アプリと同じ印・買い目を出す：npx tsx scripts/probe/tokyo_eval.ts 出力.json...（最初のファイルは買い目も）
import { existsSync, readFileSync } from "node:fs";
import { horseOddsOf, planBets, planMarks, betLists, raceConfidence, type PlanHorse } from "../../app/lib/raceBets";
import { valueLabels } from "../../app/lib/market";
import { longshotRatios } from "../../app/lib/longshot";
const O = JSON.parse(readFileSync(process.env.ODDS ?? "/tmp/odds.json", "utf8")) as Record<string, number>;
const odds: any = { win: Object.fromEntries(Object.entries(O).map(([k, v]) => [k, { min: v, max: null }])), place: {}, umaren: {}, wide: {}, trio: {}, trifecta: {} };
process.argv.slice(2).forEach((f, k) => {
  const d = JSON.parse(readFileSync(f, "utf8")); const vm = d.ml.valueModel;
  const hs = d.results.map((r: any) => ({ name: r.name, num: r.raceEntry.horseNumber, p: r.prediction }));
  const ph: PlanHorse[] = hs.map((h: any) => ({ id: String(h.num), num: h.num, top3: h.p.probability, baseWin: h.p.baseWinProbability }));
  const values = valueLabels(new Map(hs.map((h: any) => [h.num, h.p.baseProbability])), odds.win, vm);
  const lm = "data/ml/pre/model_longshot.json";
  const ls = existsSync(lm) ? new Map([...longshotRatios(JSON.parse(readFileSync(lm, "utf8")), hs.map((h: any) => ({ n: h.num, x: h.p.inputRow, top3: h.p.baseProbability, win: h.p.baseWinProbability })), new Map(Object.entries(O).map(([a, b]) => [Number(a), b])))].map(([n, r]) => [n, r.ratio])) : null;
  const ho = horseOddsOf(ph, odds); const marks = planMarks(ph, odds, values, ls, ho, vm.win);
  console.log("==", f);
  for (const h of [...hs].sort((a: any, b: any) => b.p.winProbability - a.p.winProbability)) {
    const m = marks.get(String(h.num)); const v = values!.get(h.num)!; const pc = (x: number) => (x * 100).toFixed(1);
    console.log(m?.mark ?? "・", h.num, h.name, "勝", pc(h.p.winProbability), "連", pc(h.p.top2Probability), "複", pc(h.p.probability), "合わせ", pc(v.combined), "比", v.ratio.toFixed(2), "☆", ls?.get(h.num)?.toFixed(2) ?? "", m?.recommend ?? "", m?.expensive ? "割高" : "", "走", h.p.priorRuns, "騎", h.p.jockeyName);
  }
  if (k === 0) {
    const plans = planBets(ph, marks, ho, odds, values);
    console.log(JSON.stringify(raceConfidence(ph, marks, plans)));
    for (const mode of ["high", "prob"] as const) console.log(mode, JSON.stringify(betLists(plans, odds, mode, { graded: true })).slice(0, 5000));
  }
});
