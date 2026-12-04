// 買い目「確率が高い」（画面の初期表示）と「確率順」の過去成績（2026-12-04、依頼者の指示。検証だけ）。
//   cd scripts/ml && python high_prob_inputs.py && npx tsx high_prob_bets.ts   # → data/ml/high_prob_bets.json
// 画面と同じ計算（app/lib/raceBets.ts。day_bets.ts と同じ手順）：本体の確率に T（入力ではかけ済み）→ 合計3にそろえる → 市場と合わせる → 印 → 買い目。
// 入力は high_prob_inputs.py が年ごとに書く data/ml/cache/high_prob/{年}.json.gz（その年より前で学習したモデル・前の年の係数・☆の10本）。
// 1点100円・確定オッズ・確定の払戻。組み合わせのオッズがないので、馬連・3連複を実際のオッズと合わせる部分は使わない。
// 95% はレースを選び直すブートストラップ（2,000回）。分ける区切り：2023年・2024年・2025年・2026年（11-20 まで）・2026-11-21 以降、それぞれ全部と新馬を除く
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { gunzipSync, gzipSync } from "node:zlib";
import { valueLabels, type ValueModel } from "@/app/lib/market";
import { longshotRatios, type LongshotModel } from "@/app/lib/longshot";
import { MARK_BET_POINTS, MARK_BET_TYPES } from "@/app/lib/markBets";
import { normalizeSum } from "@/app/lib/ml/model";
import { betLists, HIGH_PROB, horseOddsOf, planBets, planMarks, type PlanHorse, type PlanOdds } from "@/app/lib/raceBets";

const ML = path.resolve(__dirname, "../../data/ml");
const HOLDOUT = "2026-11-21";
type InHorse = { n: number; finish: number; odds: number; top3: number; top2: number; win: number; x: (number | null)[] };
type InRace = { race_id: string; date: string; shinba: boolean; grade?: string | null; payouts: Record<string, Record<string, number>>; horses: InHorse[] };
type Input = { year: string; features: string[]; config: { valueModel: ValueModel; longshotModel: LongshotModel }; races: InRace[] };
type Mode = "high" | "prob" | "high_g"; // high_g：重賞で該当なしの券種は確率順の一番上の1点（2026-12-05。重賞だけ記録）
// 1レース・1券種：買った点数と払戻の合計、当たった点数
type Rec = { race: string; part: string; shinba: boolean; mode: Mode; type: string; points: number; hits: number; pay: number; probSum: number;
  grade?: string | null; below?: number; belowHits?: number; belowPay?: number };

const recs: Rec[] = [];
const gradedRaces: { race: string; date: string; grade: string }[] = []; // 払戻のある重賞（買い目の計算がなかったレースも入る）
const raceCount: Record<string, { all: number; noShinba: number }> = {};
for (const y of ["2023", "2024", "2025", "2026"]) {
  const inp = JSON.parse(gunzipSync(readFileSync(path.join(ML, "cache", "high_prob", `${y}.json.gz`))).toString("utf8")) as Input;
  const { valueModel, longshotModel } = inp.config;
  if (!inp.features.every((f, k) => longshotModel.features[k] === f)) throw new Error("☆の入力の並びが違う " + y);
  for (const r of inp.races) {
    const hs = r.horses;
    if (!Object.keys(r.payouts).length) continue; // 払戻がないレースは数えない
    const part = y === "2026" ? (r.date >= HOLDOUT ? "2026後" : "2026") : y;
    raceCount[part] ??= { all: 0, noShinba: 0 };
    raceCount[part].all += 1; if (!r.shinba) raceCount[part].noShinba += 1;
    const base3 = hs.map((h) => h.top3);
    const probs = normalizeSum(base3, 3);
    const plan: PlanHorse[] = hs.map((h, i) => ({ id: String(h.n), num: h.n, top3: probs[i], baseWin: h.win }));
    const odds: PlanOdds = { win: Object.fromEntries(hs.map((h) => [String(h.n), { min: h.odds, max: null }])), place: {}, umaren: {}, wide: {}, trio: {}, trifecta: {} };
    const horseOdds = horseOddsOf(plan, odds);
    const values = valueLabels(new Map(hs.map((h, i) => [h.n, base3[i]])), odds.win, valueModel);
    const longshot = new Map([...longshotRatios(longshotModel, hs.map((h) => ({ n: h.n, x: h.x, top3: h.top3, win: h.win })),
      new Map(hs.map((h) => [h.n, h.odds])))].map(([n, v]) => [n, v.ratio]));
    const marks = planMarks(plan, odds, values, longshot, horseOdds, valueModel.win ?? null);
    const plans = planBets(plan, marks, horseOdds, odds, values, valueModel.combined);
    const grade = r.grade ?? null;
    if (grade) gradedRaces.push({ race: r.race_id, date: r.date, grade });
    for (const mode of ["high", "prob", "high_g"] as const) {
      if (mode === "high_g" && !grade) continue;
      for (const l of betLists(plans, odds, mode === "high_g" ? "high" : mode, { graded: mode === "high_g" })) {
        let hits = 0, pay = 0, probSum = 0, below = 0, belowHits = 0, belowPay = 0;
        for (const t of l.tickets) {
          const p = r.payouts[l.type]?.[t.key] ?? 0;
          if (p > 0) hits += 1;
          pay += p; probSum += t.prob;
          if (t.belowThreshold) { below += 1; belowPay += p; if (p > 0) belowHits += 1; }
        }
        recs.push({ race: r.race_id, part, shinba: r.shinba, mode, type: l.type, points: l.tickets.length, hits, pay, probSum, grade, below, belowHits, belowPay });
      }
    }
  }
  console.error(y, inp.races.length, "races");
}

// 乱数（決まった種）
// mulberry32（2026-12-04：前の線形合同法は掛け算が 2^53 を超えて乱数が偏り、95% の範囲が点の値を含まないことがあった）
let seed = 12345;
const rand = () => { seed = (seed + 0x6D2B79F5) | 0; let z = Math.imul(seed ^ (seed >>> 15), 1 | seed); z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z; return ((z ^ (z >>> 14)) >>> 0) / 4294967296; };
const q = (a: number[], p: number) => { const s = [...a].sort((x, z) => x - z); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const r4 = (x: number) => Math.round(x * 10000) / 10000;

function summary(rs: Rec[], races: number) {
  // rs：対象の区切りの全レース分（点数0のレースも入る）
  const bought = rs.filter((r) => r.points > 0);
  const points = bought.reduce((s, r) => s + r.points, 0);
  const hits = bought.reduce((s, r) => s + r.hits, 0);
  const pay = bought.reduce((s, r) => s + r.pay, 0);
  if (!points) return { races, bought_races: 0 };
  const boot: number[] = [];
  for (let k = 0; k < 2000; k++) {
    let p = 0, v = 0;
    for (let j = 0; j < rs.length; j++) { const r = rs[Math.floor(rand() * rs.length)]; p += r.points; v += r.pay; }
    boot.push(p ? v / (100 * p) : NaN);
  }
  const b = boot.filter((x) => !Number.isNaN(x));
  return {
    races, bought_races: bought.length, bought_share: r4(bought.length / races), points, points_per_bought_race: r4(points / bought.length),
    hit_per_point: r4(hits / points), race_hit: r4(bought.filter((r) => r.hits > 0).length / bought.length),
    pred_hit_per_point: r4(bought.reduce((s, r) => s + r.probSum, 0) / points),
    roi: r4(pay / (100 * points)), roi_95: [r4(q(b, 0.025)), r4(q(b, 0.975))],
  };
}

const PARTS: Record<string, string[]> = {
  "2023": ["2023"], "2024": ["2024"], "2025": ["2025"], "2026": ["2026"], "2026後": ["2026後"],
  "2024〜2026（11-20まで）": ["2024", "2025", "2026"],
};
const out: Record<string, unknown> = {
  note: "画面と同じ計算（raceBets.ts）。1点100円・確定オッズ・確定の払戻（買う時点のオッズではない）。2026 は 2026-11-20 まで、2026後 は 2026-11-21 以降。"
    + "points_per_bought_race は買ったレースだけの1レースあたりの点数、hit_per_point は1点あたりの的中率、race_hit は買ったレースのうち1点でも当たった割合。"
    + "馬連・3連複を実際のオッズと合わせる部分は使わない（組み合わせのオッズが 2026-09-26 からしかない）。95% はレースを選び直すブートストラップ（2,000回）",
  high_prob: HIGH_PROB, prob_points: MARK_BET_POINTS, races: raceCount, results: {},
};
const res = out.results as Record<string, unknown>;
for (const [name, parts] of Object.entries(PARTS)) {
  for (const sub of ["全部", "新馬を除く"] as const) {
    const races = parts.reduce((s, p) => s + (sub === "全部" ? raceCount[p]?.all ?? 0 : raceCount[p]?.noShinba ?? 0), 0);
    const byMode: Record<string, unknown> = {};
    for (const mode of ["high", "prob"] as const) {
      const byType: Record<string, unknown> = {};
      for (const t of [...MARK_BET_TYPES, "全券種"]) {
        let rs = recs.filter((r) => parts.includes(r.part) && r.mode === mode && (sub === "全部" || !r.shinba));
        if (t !== "全券種") rs = rs.filter((r) => r.type === t);
        else { // レースごとにまとめる
          const m = new Map<string, Rec>();
          for (const r of rs) { const a = m.get(r.race); if (a) { a.points += r.points; a.hits += r.hits; a.pay += r.pay; a.probSum += r.probSum; } else m.set(r.race, { ...r }); }
          rs = [...m.values()];
        }
        // 印が3頭未満などで買い目の計算がなかったレースも、買わなかったレースとして数える
        const have = new Set(rs.map((r) => r.race));
        const missing = races - have.size;
        rs = [...rs, ...Array.from({ length: Math.max(0, missing) }, (_, k) => ({ race: "none" + k, part: "", shinba: false, mode, type: t, points: 0, hits: 0, pay: 0, probSum: 0 }))];
        byType[t] = summary(rs, races);
      }
      byMode[mode === "high" ? "確率が高い" : "確率順"] = byType;
    }
    res[`${name}｜${sub}`] = byMode;
  }
}
writeFileSync(path.join(ML, "high_prob_bets.json"), JSON.stringify(out, null, 1) + "\n");
// レース・券種ごとの記録（95% などを出し直すため）
writeFileSync(path.join(ML, "high_prob_bets_recs.json.gz"), gzipSync(JSON.stringify(recs)));
writeFileSync(path.join(ML, "high_prob_graded_races.json"), JSON.stringify(gradedRaces) + "\n");
for (const [k, v] of Object.entries(res)) {
  const m = v as Record<string, Record<string, { hit_per_point?: number; roi?: number; bought_share?: number }>>;
  console.log(k, Object.entries(m).map(([mode, tt]) => mode + " " + Object.entries(tt).map(([t, s]) => `${t} ${s.bought_share ?? "-"}/${s.hit_per_point ?? "-"}/${s.roi ?? "-"}`).join("  ")).join(" || "));
}
