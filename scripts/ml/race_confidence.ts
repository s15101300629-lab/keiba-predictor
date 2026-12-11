// レースごとの「的中期待度」（★）の検証（2026-12-11、依頼者の提案。検証だけで画面・モデルは変えない）。
//   cd scripts/ml && python high_prob_inputs.py && npx tsx race_confidence.ts   # → data/ml/race_confidence.json
// 入力は high_prob_bets.ts と同じ data/ml/cache/high_prob/{年}.json.gz（その年より前で学習したモデル・前の年の係数・☆の10本）。
// 印・買い目は画面と同じ計算（raceBets.ts の planMarks・planBets・betLists）。組み合わせのオッズと合わせる部分は使わない。
// レースの点（どれも発走前に分かる値だけ）：
//   A 印の中で収まる確率：ハービル（合わせた3着以内確率から逆算した強さ）で「1〜3着がすべて印の馬（◎○▲☆△）」になる確率
//   B 上位5頭で収まる確率：同じ計算で「1〜3着がすべて合わせた3着以内確率の上位5頭」
//   C 本命の強さ：◎の合わせた3着以内確率
//   D 1番人気の強さ：1番人気の単勝オッズの逆数（市場だけ）
// ★の分け方：前の年の点の3等分の境目（★1＝下 1/3、★3＝上 1/3）。2024年は 2023年の境目で分ける
// 1点100円・確定オッズ・確定の払戻
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { valueLabels, type ValueModel } from "@/app/lib/market";
import { longshotRatios, type LongshotModel } from "@/app/lib/longshot";
import { MARK_BET_TYPES } from "@/app/lib/markBets";
import { normalizeSum } from "@/app/lib/ml/model";
import { betLists, horseOddsOf, planBets, planMarks, type PlanHorse, type PlanOdds } from "@/app/lib/raceBets";

const ML = path.resolve(__dirname, "../../data/ml");
const HOLDOUT = "2026-11-21";
type InHorse = { n: number; finish: number; odds: number; top3: number; top2: number; win: number; x: (number | null)[] };
type InRace = { race_id: string; date: string; shinba: boolean; grade?: string | null; payouts: Record<string, Record<string, number>>; horses: InHorse[] };
type Input = { year: string; features: string[]; config: { valueModel: ValueModel; longshotModel: LongshotModel }; races: InRace[] };
const SCORES = ["A", "B", "C", "D"] as const;
type Score = (typeof SCORES)[number];
type Bet = { points: number; hits: number; pay: number };
type Row = {
  race: string; part: string; shinba: boolean; n: number; marked: number; score: Record<Score, number>;
  inMarks: boolean; inTop5: boolean; honmeiTop3: boolean; fav1Top3: boolean; trifecta: number; trio: number;
  prob: Record<string, Bet>; high: Record<string, Bet>;
};

// ハービル：強さ s（合計1）で、1〜3着がすべて集合 m に入る確率
function harvilleIn(s: number[], m: boolean[]): number {
  let p = 0;
  for (let i = 0; i < s.length; i++) {
    if (!m[i]) continue;
    for (let j = 0; j < s.length; j++) {
      if (j === i || !m[j]) continue;
      for (let k = 0; k < s.length; k++) {
        if (k === i || k === j || !m[k]) continue;
        p += s[i] * (s[j] / (1 - s[i])) * (s[k] / (1 - s[i] - s[j]));
      }
    }
  }
  return p;
}

const rows: Row[] = [];
for (const y of ["2023", "2024", "2025", "2026"]) {
  const inp = JSON.parse(gunzipSync(readFileSync(path.join(ML, "cache", "high_prob", `${y}.json.gz`))).toString("utf8")) as Input;
  const { valueModel, longshotModel } = inp.config;
  for (const r of inp.races) {
    const hs = r.horses;
    if (!Object.keys(r.payouts).length || hs.length < 5) continue;
    const part = y === "2026" ? (r.date >= HOLDOUT ? "2026後" : "2026") : y;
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
    if (!plans.all) continue;
    const s = plans.p;
    const sum = s.reduce((a, b) => a + b, 0);
    const sn = s.map((v) => v / sum);
    const mk = hs.map((h) => marks.get(String(h.n))?.mark ?? null);
    const inM = mk.map((m) => m != null && m !== "消");
    const comb = hs.every((h) => values?.get(h.n)?.combined != null) ? normalizeSum(hs.map((h) => values!.get(h.n)!.combined), 3) : probs;
    const order = comb.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0] || hs[a[1]].n - hs[b[1]].n).map((x) => x[1]);
    const top5 = hs.map(() => false); for (const i of order.slice(0, 5)) top5[i] = true;
    const hon = mk.indexOf("◎");
    const favOdds = Math.min(...hs.map((h) => h.odds).filter((o) => o > 0));
    const fav = hs.findIndex((h) => h.odds === favOdds);
    const placed = hs.map((h) => h.finish >= 1 && h.finish <= 3);
    const tri = Object.values(r.payouts["3連単"] ?? {})[0] ?? 0;
    const trio = Object.values(r.payouts["3連複"] ?? {})[0] ?? 0;
    const bets = (mode: "prob" | "high") => {
      const o: Record<string, Bet> = {};
      for (const l of betLists(plans, odds, mode)) {
        let hits = 0, pay = 0;
        for (const t of l.tickets) { const p = r.payouts[l.type]?.[t.key] ?? 0; if (p > 0) hits += 1; pay += p; }
        o[l.type] = { points: l.tickets.length, hits, pay };
      }
      return o;
    };
    rows.push({
      race: r.race_id, part, shinba: r.shinba, n: hs.length, marked: inM.filter(Boolean).length,
      score: { A: harvilleIn(sn, inM), B: harvilleIn(sn, top5), C: hon >= 0 ? comb[hon] : 0, D: favOdds > 0 ? 1 / favOdds : 0 },
      inMarks: placed.every((p, i) => !p || inM[i]), inTop5: placed.every((p, i) => !p || top5[i]),
      honmeiTop3: hon >= 0 && placed[hon], fav1Top3: fav >= 0 && placed[fav], trifecta: tri, trio,
      prob: bets("prob"), high: bets("high"),
    });
  }
  console.error(y, "done", rows.length);
}

const r4 = (x: number) => Math.round(x * 10000) / 10000;
const q = (a: number[], p: number) => { const v = [...a].sort((x, z) => x - z); return v[Math.min(v.length - 1, Math.floor(p * v.length))]; };
const mean = (a: number[]) => (a.length ? a.reduce((x, z) => x + z, 0) / a.length : NaN);
const median = (a: number[]) => (a.length ? q(a, 0.5) : NaN);
let seed = 12345;
const rand = () => { seed = (seed + 0x6D2B79F5) | 0; let z = Math.imul(seed ^ (seed >>> 15), 1 | seed); z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z; return ((z ^ (z >>> 14)) >>> 0) / 4294967296; };

function betSummary(rs: Row[], mode: "prob" | "high", type: string | null) {
  const get = (r: Row) => {
    const b = r[mode];
    if (type) return b[type] ?? { points: 0, hits: 0, pay: 0 };
    return Object.values(b).reduce((a, x) => ({ points: a.points + x.points, hits: a.hits + x.hits, pay: a.pay + x.pay }), { points: 0, hits: 0, pay: 0 });
  };
  const bs = rs.map(get);
  const points = bs.reduce((a, b) => a + b.points, 0), pay = bs.reduce((a, b) => a + b.pay, 0);
  const bought = bs.filter((b) => b.points > 0);
  const boot: number[] = [];
  for (let k = 0; k < 1000 && points; k++) {
    let p = 0, v = 0;
    for (let j = 0; j < bs.length; j++) { const b = bs[Math.floor(rand() * bs.length)]; p += b.points; v += b.pay; }
    if (p) boot.push(v / (100 * p));
  }
  return {
    bought_share: r4(bought.length / rs.length), race_hit: bought.length ? r4(bought.filter((b) => b.hits > 0).length / bought.length) : null,
    roi: points ? r4(pay / (100 * points)) : null, roi_95: points ? [r4(q(boot, 0.025)), r4(q(boot, 0.975))] : null,
  };
}

function groupSummary(rs: Row[]) {
  const all = Object.fromEntries(MARK_BET_TYPES.map((t) => [t, betSummary(rs, "prob", t)]));
  return {
    races: rs.length,
    marked_mean: r4(mean(rs.map((r) => r.marked))), field_mean: r4(mean(rs.map((r) => r.n))),
    in_marks: r4(mean(rs.map((r) => +r.inMarks))), in_top5: r4(mean(rs.map((r) => +r.inTop5))),
    honmei_top3: r4(mean(rs.map((r) => +r.honmeiTop3))), fav1_top3: r4(mean(rs.map((r) => +r.fav1Top3))),
    trifecta_median: median(rs.map((r) => r.trifecta)), trio_median: median(rs.map((r) => r.trio)),
    prob_all: betSummary(rs, "prob", null), prob_by_type: all, high_all: betSummary(rs, "high", null),
  };
}

const parts = ["2023", "2024", "2025", "2026", "2026後"];
const out: Record<string, unknown> = {
  note: "レースごとの的中期待度（★）の検証。★は前の年の点の3等分の境目で分ける（2024年は 2023年の境目）。2026 は 2026-11-20 まで、2026後 は 2026-11-21 以降（2026年の境目を使わず 2025年の境目）。"
    + "in_marks＝1〜3着がすべて印の馬（消を除く）だった割合、in_top5＝合わせた3着以内確率の上位5頭に収まった割合、honmei_top3＝◎の3着内率、fav1_top3＝1番人気の3着内率、"
    + "trifecta_median・trio_median＝3連単・3連複の払戻の中央値（円）、prob_all＝確率順の買い目の全券種（race_hit は1点でも当たったレースの割合）、high_all＝「確率が高い」の全券種。1点100円・確定オッズ・確定の払戻。95% はレースを選び直すブートストラップ（1,000回）",
  scores: { A: "印の中で収まる確率（ハービル）", B: "上位5頭で収まる確率（ハービル）", C: "◎の合わせた3着以内確率", D: "1番人気の単勝オッズの逆数" },
  results: {},
};
const res = out.results as Record<string, unknown>;
for (const sub of ["全部", "新馬を除く"] as const) {
  const use = rows.filter((r) => sub === "全部" || !r.shinba);
  const bySc: Record<string, unknown> = {};
  for (const sc of SCORES) {
    const byPart: Record<string, unknown> = {};
    for (let k = 1; k < parts.length; k++) {
      const p = parts[k];
      const prevPart = p === "2026後" ? "2025" : parts[k - 1];
      const prevScores = use.filter((r) => r.part === prevPart).map((r) => r.score[sc]);
      const cut = [q(prevScores, 1 / 3), q(prevScores, 2 / 3)];
      const cur = use.filter((r) => r.part === p);
      const star = (v: number) => (v >= cut[1] ? 3 : v >= cut[0] ? 2 : 1);
      byPart[p] = {
        cut: cut.map(r4), all: groupSummary(cur),
        stars: Object.fromEntries([1, 2, 3].map((st) => ["★".repeat(st), groupSummary(cur.filter((r) => star(r.score[sc]) === st))])),
      };
    }
    bySc[sc] = byPart;
  }
  // 点どうしの関係（2024〜2026年、11-20まで）
  const ev = use.filter((r) => ["2024", "2025", "2026"].includes(r.part));
  const corr = (a: number[], b: number[]) => {
    const ma = mean(a), mb = mean(b);
    let x = 0, ya = 0, yb = 0;
    for (let i = 0; i < a.length; i++) { x += (a[i] - ma) * (b[i] - mb); ya += (a[i] - ma) ** 2; yb += (b[i] - mb) ** 2; }
    return r4(x / Math.sqrt(ya * yb));
  };
  const cm: Record<string, number> = {};
  for (const a of SCORES) for (const b of SCORES) if (a < b) cm[a + "-" + b] = corr(ev.map((r) => r.score[a]), ev.map((r) => r.score[b]));
  res[sub] = { by_score: bySc, correlation_2024_2026: cm };
}
writeFileSync(path.join(ML, "race_confidence.json"), JSON.stringify(out, null, 1) + "\n");
// レースごとの点と結果（作り直さずに分け方を変えて見るため）
writeFileSync(path.join(ML, "race_confidence_rows.json"),
  JSON.stringify(rows.map((r) => ({ ...r, score: Object.fromEntries(SCORES.map((s) => [s, r4(r.score[s])])) }))) + "\n");
for (const sub of ["全部", "新馬を除く"]) {
  const bs = (res[sub] as { by_score: Record<string, Record<string, { stars: Record<string, ReturnType<typeof groupSummary>> }>> }).by_score;
  for (const sc of SCORES) for (const p of ["2024", "2025", "2026"]) {
    console.log(sub, sc, p, Object.entries(bs[sc][p].stars).map(([k, g]) => `${k} 収まり${g.in_marks} ◎${g.honmei_top3} 3単中央${g.trifecta_median} 確率順${g.prob_all.roi} 高${g.high_all.roi}`).join(" | "));
  }
}
