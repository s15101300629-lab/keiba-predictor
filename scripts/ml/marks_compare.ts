// 印の意味の変更（2026-12-06、依頼者の方針）の前→今の比べ。検証だけ。
//   cd scripts/ml && python high_prob_inputs.py && npx tsx marks_compare.ts   # → data/ml/marks_compare.json
// 入力は high_prob_inputs.py が書く data/ml/cache/high_prob/{年}.json.gz（その年より前で学習したモデル・前の年の係数・☆の10本。画面と同じ計算）。
// 前＝scripts/ml/marks_old.ts（2026-12-05 までの決め方）、今＝app/lib/marks.ts。印のほかは同じ（確率・合わせる係数・☆の2段目は変えない）。
// 確定オッズ・確定の払戻での計算（買う時点のオッズではない）。95% はレースを選び直すブートストラップ（2,000回）。
//
// 推奨の表示の基準（結果を見る前に決めた。依頼者の指示、2026-12-06）：
//   推奨の△の3着内率が、2024・2025・2026年の3年とも推奨以外の△より高い（全部のレース）→ 推奨を表示する。満たさない年があれば表示は作らない
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { valueLabels, type ValueModel } from "@/app/lib/market";
import { longshotRatios, type LongshotModel } from "@/app/lib/longshot";
import { MARK_BET_TYPES } from "@/app/lib/markBets";
import { MIDDLE_POP, type AiMark, type MarkResult } from "@/app/lib/marks";
import { normalizeSum } from "@/app/lib/ml/model";
import { betLists, horseOddsOf, markInputs, planBets, planMarks, starTickets, type PlanHorse, type PlanOdds } from "@/app/lib/raceBets";
import { assignAiMarksOld } from "./marks_old";

const ML = path.resolve(__dirname, "../../data/ml");
const YEARS = ["2024", "2025", "2026"];
const MARKS: AiMark[] = ["◎", "○", "▲", "☆", "△", "消"];
type InHorse = { n: number; finish: number; odds: number; top3: number; top2: number; win: number; x: (number | null)[] };
type InRace = { race_id: string; date: string; shinba: boolean; payouts: Record<string, Record<string, number>>; horses: InHorse[] };
type Input = { year: string; features: string[]; config: { valueModel: ValueModel; longshotModel: LongshotModel }; races: InRace[] };

// 1頭の記録
type HorseRec = { mark: string; ex: boolean; rec: string; win: number; in3: number; winPay: number; placePay: number; mkt: number | null; pop: number | null; aiTop3: number };
// 1レースの記録
type RaceRec = {
  year: string; shinba: boolean; old: HorseRec[]; now: HorseRec[];
  same: Record<"◎" | "○" | "▲", boolean | null>; // 前と同じ馬か（両方にいるとき）
  recOverSan: boolean | null; // 推奨の△の3着以内確率が▲より高い（両方いるとき）
  bets: Record<"old" | "now", Record<string, Record<string, { points: number; hits: number; pay: number }>>>; // 選び方 → 券種
};
const races: RaceRec[] = [];

function marksOf(m: Map<string, MarkResult>, hs: InHorse[], probs: number[], values: ReturnType<typeof valueLabels>, horseOdds: ReturnType<typeof horseOddsOf>,
  pay: (t: string, k: string) => number): HorseRec[] {
  return hs.map((h, i) => {
    const r = m.get(String(h.n)) as (MarkResult & { expensive?: boolean; recommend?: string }) | undefined;
    return { mark: r?.mark ?? "", ex: !!r?.expensive, rec: r?.recommend ?? "", win: h.finish === 1 ? 1 : 0, in3: h.finish >= 1 && h.finish <= 3 ? 1 : 0,
      winPay: pay("単勝", String(h.n)), placePay: pay("複勝", String(h.n)), mkt: values?.get(h.n)?.market ?? null, pop: horseOdds.get(String(h.n))?.popularity ?? null, aiTop3: probs[i] };
  });
}

for (const y of YEARS) {
  const inp = JSON.parse(gunzipSync(readFileSync(path.join(ML, "cache", "high_prob", `${y}.json.gz`))).toString("utf8")) as Input;
  const { valueModel, longshotModel } = inp.config;
  if (!inp.features.every((f, k) => longshotModel.features[k] === f)) throw new Error("☆の入力の並びが違う " + y);
  for (const r of inp.races) {
    const hs = r.horses;
    if (!Object.keys(r.payouts).length || !r.payouts["単勝"]) continue; // 払戻がないレースは数えない
    const base3 = hs.map((h) => h.top3);
    const probs = normalizeSum(base3, 3);
    const plan: PlanHorse[] = hs.map((h, i) => ({ id: String(h.n), num: h.n, top3: probs[i], baseWin: h.win }));
    const odds: PlanOdds = { win: Object.fromEntries(hs.map((h) => [String(h.n), { min: h.odds, max: null }])), place: {}, umaren: {}, wide: {}, trio: {}, trifecta: {} };
    const horseOdds = horseOddsOf(plan, odds);
    const values = valueLabels(new Map(hs.map((h, i) => [h.n, base3[i]])), odds.win, valueModel);
    const longshot = new Map([...longshotRatios(longshotModel, hs.map((h) => ({ n: h.n, x: h.x, top3: h.top3, win: h.win })),
      new Map(hs.map((h) => [h.n, h.odds])))].map(([n, v]) => [n, v.ratio]));
    const pay = (t: string, k: string) => r.payouts[t]?.[k] ?? 0;
    const nowM = planMarks(plan, odds, values, longshot, horseOdds, valueModel.win ?? null);
    const oldM = assignAiMarksOld(markInputs(plan, values, longshot, horseOdds), values ? valueModel.win ?? null : null);
    const bets = { old: {}, now: {} } as RaceRec["bets"];
    for (const [k, m] of [["old", oldM], ["now", nowM]] as const) {
      const plans = planBets(plan, m, horseOdds, odds, values, valueModel.combined);
      for (const mode of ["high", "prob"] as const) {
        const byType: Record<string, { points: number; hits: number; pay: number }> = {};
        for (const l of betLists(plans, odds, mode)) {
          byType[l.type] = { points: l.tickets.length, hits: l.tickets.filter((t) => pay(l.type, t.key) > 0).length, pay: l.tickets.reduce((s, t) => s + pay(l.type, t.key), 0) };
        }
        bets[k][mode] = byType;
      }
      const star: Record<string, { points: number; hits: number; pay: number }> = {};
      for (const t of starTickets(plan, m, horseOdds, odds)) {
        const a = (star[t.kind] ??= { points: 0, hits: 0, pay: 0 });
        const p = pay(t.type, t.key);
        a.points += 1; a.pay += p; if (p > 0) a.hits += 1;
      }
      bets[k].star = star;
    }
    const who = (m: Map<string, MarkResult>, x: string) => [...m].find(([, v]) => v.mark === x)?.[0] ?? null;
    const same = Object.fromEntries((["◎", "○", "▲"] as const).map((x) => {
      const a = who(oldM, x), b = who(nowM, x);
      return [x, a && b ? a === b : null];
    })) as RaceRec["same"];
    const recId = [...nowM].find(([, v]) => (v as { recommend?: string }).recommend)?.[0] ?? null;
    const sanId = who(nowM, "▲");
    const t3 = (id: string) => probs[hs.findIndex((h) => String(h.n) === id)];
    races.push({ year: y, shinba: r.shinba, old: marksOf(oldM, hs, probs, values, horseOdds, pay), now: marksOf(nowM, hs, probs, values, horseOdds, pay), same,
      recOverSan: recId && sanId ? t3(recId) > t3(sanId) : null, bets });
  }
  console.error(y, "done");
}

// 乱数（mulberry32、決まった種）
let seed = 20261206;
const rand = () => { seed = (seed + 0x6D2B79F5) | 0; let z = Math.imul(seed ^ (seed >>> 15), 1 | seed); z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z; return ((z ^ (z >>> 14)) >>> 0) / 4294967296; };
const q = (a: number[], p: number) => { const s = [...a].sort((x, z) => x - z); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const r4 = (x: number) => Math.round(x * 10000) / 10000;
const B = 2000;

/** 馬の集まりの成績. */
function horseStats(hs: HorseRec[]) {
  const n = hs.length;
  if (!n) return { n: 0 };
  const sum = (f: (h: HorseRec) => number) => hs.reduce((s, h) => s + f(h), 0);
  return { n, win_rate: r4(sum((h) => h.win) / n), top3_rate: r4(sum((h) => h.in3) / n), win_roi: r4(sum((h) => h.winPay) / (100 * n)),
    place_roi: r4(sum((h) => h.placePay) / (100 * n)) };
}
/** レースごとの (分子, 分母) の比の 95%（レースを選び直す）. */
function bootRatio(per: [number, number][]) {
  const out: number[] = [];
  for (let b = 0; b < B; b++) {
    let a = 0, c = 0;
    for (let j = 0; j < per.length; j++) { const x = per[Math.floor(rand() * per.length)]; a += x[0]; c += x[1]; }
    out.push(c ? a / c : NaN);
  }
  const v = out.filter((x) => !Number.isNaN(x));
  return [r4(q(v, 0.025)), r4(q(v, 0.975))];
}
/** 2つの比の差 (a1/c1 − a2/c2) の 95%. */
function bootDiff(per: [number, number, number, number][]) {
  const out: number[] = [];
  for (let b = 0; b < B; b++) {
    let a1 = 0, c1 = 0, a2 = 0, c2 = 0;
    for (let j = 0; j < per.length; j++) { const x = per[Math.floor(rand() * per.length)]; a1 += x[0]; c1 += x[1]; a2 += x[2]; c2 += x[3]; }
    out.push(c1 && c2 ? a1 / c1 - a2 / c2 : NaN);
  }
  const v = out.filter((x) => !Number.isNaN(x));
  return [r4(q(v, 0.025)), r4(q(v, 0.975))];
}

function summarize(rs: RaceRec[]) {
  const all = (k: "old" | "now") => rs.flatMap((r) => r[k]);
  const marks: Record<string, unknown> = {};
  for (const m of MARKS) marks[m] = { old: horseStats(all("old").filter((h) => h.mark === m)), now: horseStats(all("now").filter((h) => h.mark === m)) };
  const changed = Object.fromEntries((["◎", "○", "▲"] as const).map((x) => {
    const v = rs.map((r) => r.same[x]).filter((s): s is boolean => s != null);
    return [x, { races: v.length, changed_share: r4(v.filter((s) => !s).length / v.length) }];
  }));
  const ex = Object.fromEntries((["◎", "○", "▲"] as const).map((x) => [x, horseStats(all("now").filter((h) => h.mark === x && h.ex))]));
  ex["◎○▲"] = horseStats(all("now").filter((h) => h.ex));
  // 人気順の1・2・3番人気（印と同じ表に並べる。前・今で同じ）
  const popRows = Object.fromEntries([1, 2, 3].map((k) => [`${k}番人気`, horseStats(all("now").filter((h) => h.pop === k))]));
  // ◎が1番人気と同じだったレース（前・今）と、違ったレースの◎と1番人気
  const honmei = (k: "old" | "now") => {
    const rr = rs.filter((r) => r[k].some((h) => h.mark === "◎") && r[k].some((h) => h.pop === 1));
    const diff = rr.filter((r) => !r[k].some((h) => h.mark === "◎" && h.pop === 1));
    return { races: rr.length, same_share: r4(1 - diff.length / (rr.length || 1)), differ_races: diff.length,
      differ_honmei: horseStats(diff.flatMap((r) => r[k].filter((h) => h.mark === "◎"))), differ_fav: horseStats(diff.flatMap((r) => r[k].filter((h) => h.pop === 1))) };
  };
  const honmeiFav = { old: honmei("old"), now: honmei("now") };
  ex["◎○▲（割高でない）"] = horseStats(all("now").filter((h) => ["◎", "○", "▲"].includes(h.mark) && !h.ex));
  // 推奨の△と、推奨以外の△
  const perRec: [number, number, number, number][] = rs.map((r) => {
    const a = r.now.filter((h) => h.rec), b = r.now.filter((h) => h.mark === "△" && !h.rec);
    return [a.reduce((s, h) => s + h.in3, 0), a.length, b.reduce((s, h) => s + h.in3, 0), b.length];
  });
  const rec = all("now").filter((h) => h.rec), other = all("now").filter((h) => h.mark === "△" && !h.rec);
  const recStats = horseStats(rec) as { top3_rate?: number }, otherStats = horseStats(other) as { top3_rate?: number };
  // 推奨が5〜9番人気（推奨・中穴）：3着内率と、補正した市場の3着以内（オッズの見込み）
  const mid = all("now").filter((h) => h.rec === "推奨・中穴");
  const perMid: [number, number, number, number][] = rs.map((r) => {
    const a = r.now.filter((h) => h.rec === "推奨・中穴");
    return [a.reduce((s, h) => s + h.in3, 0), a.length, a.reduce((s, h) => s + (h.mkt ?? 0), 0), a.length];
  });
  const midIn3 = mid.reduce((s, h) => s + h.in3, 0) / (mid.length || 1), midMkt = mid.reduce((s, h) => s + (h.mkt ?? 0), 0) / (mid.length || 1);
  // 推奨の△の3着以内確率が▲より高いレース
  const both = rs.filter((r) => r.recOverSan != null);
  const over = both.filter((r) => r.recOverSan);
  const pick = (r: RaceRec, f: (h: HorseRec) => boolean) => r.now.filter(f);
  const overRec = horseStats(over.flatMap((r) => pick(r, (h) => !!h.rec))), overSan = horseStats(over.flatMap((r) => pick(r, (h) => h.mark === "▲")));
  // 買い目
  const bets: Record<string, unknown> = {};
  for (const mode of ["high", "prob", "star"]) {
    const types = mode === "star" ? ["ワイド◎-☆", "ワイド○-☆", "3連複◎○-☆"] : [...MARK_BET_TYPES];
    const byType: Record<string, unknown> = {};
    for (const t of [...types, "全券種"]) {
      const one = (k: "old" | "now") => {
        let points = 0, hits = 0, pay = 0, bought = 0;
        for (const r of rs) {
          const m = r.bets[k][mode] ?? {};
          const xs = t === "全券種" ? Object.values(m) : m[t] ? [m[t]] : [];
          const p = xs.reduce((s, x) => s + x.points, 0);
          if (p) bought++;
          points += p; hits += xs.reduce((s, x) => s + x.hits, 0); pay += xs.reduce((s, x) => s + x.pay, 0);
        }
        return { bought_races: bought, points, hit_per_point: points ? r4(hits / points) : null, roi: points ? r4(pay / (100 * points)) : null };
      };
      byType[t] = { old: one("old"), now: one("now") };
    }
    bets[mode === "high" ? "確率が高い" : mode === "prob" ? "確率順（印から作る買い目）" : "☆の買い目"] = byType;
  }
  return {
    races: rs.length, marks, popularity: popRows, honmei_fav: honmeiFav, changed, expensive: ex,
    recommend: { ...recStats, top3_95: bootRatio(perRec.map((x) => [x[0], x[1]])), other_triangle: { ...otherStats, top3_95: bootRatio(perRec.map((x) => [x[2], x[3]])) },
      diff: r4((recStats.top3_rate ?? 0) - (otherStats.top3_rate ?? 0)), diff_95: bootDiff(perRec) },
    recommend_middle: { n: mid.length, top3_rate: r4(midIn3), market_top3: r4(midMkt), diff: r4(midIn3 - midMkt), diff_95: bootDiff(perMid), pop_range: MIDDLE_POP },
    recommend_over_san: { races: both.length, share: r4(over.length / (both.length || 1)), recommend: overRec, san: overSan },
    bets,
  };
}

const out: Record<string, unknown> = {
  note: "前＝2026-12-05 までの印（◎＝勝率1位で割高なら次、○＝残りで3着以内確率1位、▲＝勝率上位4頭で単勝の回収見込み1位）、今＝◎○▲＝AI の勝率1・2・3位。"
    + "画面と同じ計算（raceBets.ts）。前年までで学習したモデル。確定オッズ・確定の払戻（買う時点のオッズではない）。2026 は 2026-11-21 以降も含む。"
    + "買い目は組み合わせのオッズと合わせる部分なし。95% はレースを選び直すブートストラップ（2,000回）。market_top3 は補正した市場の3着以内（オッズの見込み）",
  criterion: "推奨の△の3着内率が 2024・2025・2026年の3年とも推奨以外の△より高い（全部のレース）なら推奨を表示する（結果を見る前に決めた）",
  results: {},
};
const res = out.results as Record<string, unknown>;
for (const y of [...YEARS, "2024〜2026"]) {
  for (const sub of ["全部", "新馬を除く"] as const) {
    const rs = races.filter((r) => (y === "2024〜2026" || r.year === y) && (sub === "全部" || !r.shinba));
    res[`${y}｜${sub}`] = summarize(rs);
  }
}
const passed = YEARS.every((y) => {
  const s = res[`${y}｜全部`] as { recommend: { top3_rate: number; other_triangle: { top3_rate: number } } };
  return s.recommend.top3_rate > s.recommend.other_triangle.top3_rate;
});
out.criterion_passed = passed;
writeFileSync(path.join(ML, "marks_compare.json"), JSON.stringify(out, null, 1) + "\n");
for (const y of YEARS) {
  const s = res[`${y}｜全部`] as ReturnType<typeof summarize>;
  console.log(y, "◎＝1番人気", JSON.stringify(s.honmei_fav.now.same_share), JSON.stringify(s.changed), "推奨", JSON.stringify(s.recommend));
}
console.log("推奨の基準", passed ? "満たす" : "満たさない");
