// AI印と、印から作る買い目を1レース分まとめて決める（2026-11-24）。
// レース詳細の画面（app/race/[raceId]/page.tsx の MarksPanel）と、毎日の買い方の成績（scripts/ml/day_bets.ts）の両方がこれを使う。
// 同じ入力なら画面と同じ印・買い目になる。

import { assignAiMarks, type AiMark, type MarkResult } from "./marks";
import { evPlan, hitProbOf, MARK_BET_POINTS, MARK_BET_TYPES, markBetCandidates, poolWithComboOdds, strengthsFromTop3,
  type MarkBetTicket, type MarkBetType } from "./markBets";
import type { OddsTable, ValueResult } from "./market";
import { normalizeSum } from "./ml/model";

export type PlanHorse = {
  id: string;
  num: number;
  top3: number; // 3着以内確率（合計3にそろえた後。AIスコアの元）
  baseWin: number | null; // AI の勝率（T を掛けた後、合計をそろえる前）
};
export type PlanOdds = { win: OddsTable; place: OddsTable; umaren: OddsTable; wide: OddsTable; trio: OddsTable; trifecta: OddsTable };
export type HorseOddsInfo = { win: number | null; place: { min: number; max: number | null } | null; popularity: number | null };

/** 単勝オッズの低い順の人気（同じオッズは馬番の小さい順。2026-12-04 から。前は並べた順で、答え合わせ（day_bets.ts）では着順だった）. 学習（scripts/ml/popularity.py）・longshot.ts と同じ. */
export function horseOddsOf(hs: { id: string; num: number | null }[], odds: PlanOdds | null): Map<string, HorseOddsInfo> {
  const out = new Map<string, HorseOddsInfo>();
  if (!odds) return out;
  const nums = hs.map((h) => h.num).filter((n): n is number => n != null && !!odds.win[String(n)]?.min);
  const pop = new Map([...nums].sort((a, b) => odds.win[String(a)].min - odds.win[String(b)].min || a - b).map((n, i) => [n, i + 1]));
  for (const h of hs) {
    if (h.num == null) continue;
    out.set(h.id, { win: odds.win[String(h.num)]?.min ?? null, place: odds.place[String(h.num)] ?? null, popularity: pop.get(h.num) ?? null });
  }
  return out;
}

/** AI印. values：目安（valueLabels）、longshot：馬番 → ☆の2段目の倍率. */
export function planMarks(hs: PlanHorse[], odds: PlanOdds | null, values: Map<number, ValueResult> | null, longshot: Map<number, number> | null,
  horseOdds: Map<string, HorseOddsInfo>, winCoef: { ai: number; market: number } | null): Map<string, MarkResult> {
  const rows = hs.filter((h) => h.baseWin != null);
  return assignAiMarks(rows.map((h) => {
    const v = values?.get(h.num) ?? null;
    const o = horseOdds.get(h.id);
    return { id: h.id, win: h.baseWin!, top3: h.top3, ratio: v?.ratio ?? null, odds: o?.win ?? null, popularity: o?.popularity ?? null,
      longshot: longshot?.get(h.num) ?? null };
  }), odds && values ? winCoef : null);
}

export type BetPlans = { all: Record<MarkBetType, MarkBetTicket[]> | null; p: number[]; usedCombined: boolean; pooled: MarkBetType[] };

/** 印から作る買い目の候補（確率の高い順）. 案1：合わせた3着以内確率から強さを逆算。案2（未検証）：馬連・3連複のオッズとも合わせる. */
export function planBets(hs: PlanHorse[], marks: Map<string, MarkResult>, horseOdds: Map<string, HorseOddsInfo>, odds: PlanOdds | null,
  values: Map<number, ValueResult> | null, valueCoef: { ai: number; market: number } | null): BetPlans {
  if (hs.length < 3) return { all: null, p: [], usedCombined: false, pooled: [] };
  const bh = hs.map((h) => ({ id: h.id, num: h.num, mark: marks.get(h.id)?.mark ?? null, aiWin: h.baseWin ?? h.top3, odds: horseOdds.get(h.id)?.win ?? null }));
  const aiT3 = hs.map((h) => h.top3);
  const comb = values && hs.every((h) => values.get(h.num)?.combined != null)
    ? normalizeSum(hs.map((h) => values.get(h.num)!.combined), 3) : null;
  const s = strengthsFromTop3(comb ?? aiT3);
  const all = markBetCandidates(bh, s);
  const pooled: MarkBetType[] = [];
  if (all && odds && valueCoef) {
    const sAi = comb ? strengthsFromTop3(aiT3) : s;
    for (const t of ["馬連", "3連複"] as const) {
      const table = odds[t === "馬連" ? "umaren" : "trio"] ?? {};
      if (!Object.keys(table).length) continue;
      const pm = poolWithComboOdds(t, sAi, bh.map((h) => h.num), table, valueCoef);
      if (!pm) continue;
      all[t] = all[t].map((c) => ({ ...c, prob: pm.get(c.key) ?? c.prob })).sort((a, b) => b.prob - a.prob);
      pooled.push(t);
    }
  }
  return { all, p: s, usedCombined: !!comb, pooled };
}

/** 券種のオッズ（ワイドは下限）. 馬単は取っていないので null. */
export function comboOdds(odds: PlanOdds | null, t: MarkBetType, key: string): { min: number; max: number | null } | undefined {
  const field = ({ ワイド: "wide", 馬連: "umaren", 馬単: null, "3連複": "trio", "3連単": "trifecta" } as const)[t];
  return field && odds ? odds[field][key] : undefined;
}

export type BetList = { type: MarkBetType; tickets: (MarkBetTicket & { ev?: number })[]; hitProb: number };

/**
 * 「確率が高い買い目」（2026-11-30、依頼者の案 c）：券種ごとに、当たる確率がしきい値以上の組だけを出す（何点になるかはレース次第。ない券種は「該当なし」）。
 * しきい値は scripts/ml/bet_threshold.py（data/ml/bet_threshold.json）の結果から。確率の見積もりは実際の的中率とよく合っていた（ワイド 40〜50% の帯で 予測 44.2%・実際 42.8% など）。
 * history：2024〜2026年（8,373レース、確定の払戻）の、しきい値以上の買い目 1点あたりの的中率・回収率。どの券種も 100% には届かない（確率が高い組は払戻が安い）
 */
export const HIGH_PROB: Record<MarkBetType, { min: number; hit: number; roi: number }> = {
  ワイド: { min: 0.4, hit: 0.492, roi: 0.852 },
  馬連: { min: 0.15, hit: 0.239, roi: 0.850 },
  馬単: { min: 0.085, hit: 0.142, roi: 0.832 },
  "3連複": { min: 0.1, hit: 0.154, roi: 0.866 },
  "3連単": { min: 0.05, hit: 0.080, roi: 0.894 },
};

/** 券種ごとの買い目. prob：確率の高い順に決まった点数、ev：期待値（確率×オッズ）の高い順、high：確率がしきい値以上の組だけ（HIGH_PROB）. */
export function betLists(plans: BetPlans, odds: PlanOdds | null, mode: "prob" | "ev" | "high"): BetList[] {
  const all = plans.all;
  if (!all) return [];
  return MARK_BET_TYPES.map((t) => {
    if (mode === "high") {
      const picked = all[t].filter((c) => c.prob >= HIGH_PROB[t].min);
      const tickets = picked.map((c) => {
        const o = comboOdds(odds, t, c.key);
        return { ...c, ev: o ? c.prob * o.min : undefined };
      });
      return { type: t, tickets, hitProb: tickets.length ? (plans.pooled.includes(t) ? tickets.reduce((a, c) => a + c.prob, 0) : hitProbOf(t, plans.p, picked)) : 0 };
    }
    if (mode === "prob") {
      const picked = all[t].slice(0, MARK_BET_POINTS[t]);
      const tickets = picked.map((c) => {
        const o = comboOdds(odds, t, c.key);
        return { ...c, ev: o ? c.prob * o.min : undefined };
      });
      return { type: t, tickets, hitProb: plans.pooled.includes(t) ? tickets.reduce((a, c) => a + c.prob, 0) : hitProbOf(t, plans.p, picked) };
    }
    const r = evPlan(t, plans.p, all[t], (key) => comboOdds(odds, t, key)?.min ?? null);
    return { type: t, tickets: r.tickets, hitProb: r.hitProb };
  });
}

export type StarTicket = { label: string; kind: "ワイド◎-☆" | "ワイド○-☆" | "3連複◎○-☆"; type: "ワイド" | "3連複"; key: string; odds: string | null };

/** 案5：☆の馬のワイド ◎-☆・○-☆と、3連複 ◎○-☆（2026-11-29 から。star_combos.py）。複勝は 2026-11-29 に依頼者の指示でやめた. */
export function starTickets(hs: PlanHorse[], marks: Map<string, MarkResult>, horseOdds: Map<string, HorseOddsInfo>, odds: PlanOdds | null): StarTicket[] {
  const numOf = (m: AiMark) => hs.find((h) => marks.get(h.id)?.mark === m)?.num ?? null;
  const fmt = (o: { min: number; max: number | null } | null | undefined) => (o ? o.min.toFixed(1) + (o.max ? "〜" + o.max.toFixed(1) : "") + "倍" : null);
  return hs.filter((h) => marks.get(h.id)?.mark === "☆").flatMap((h) => {
    const n = h.num;
    const out: StarTicket[] = [];
    for (const top of ["◎", "○"] as const) {
      const m = numOf(top);
      if (m == null) continue;
      const k = [m, n].sort((a, b) => a - b).join("-");
      out.push({ label: `ワイド ${top}${m}-☆${n}`, kind: `ワイド${top}-☆`, type: "ワイド", key: k, odds: fmt(comboOdds(odds, "ワイド", k)) });
    }
    const a = numOf("◎"), b = numOf("○");
    if (a != null && b != null) {
      const k = [a, b, n].sort((x, y) => x - y).join("-");
      out.push({ label: `3連複 ◎${a}-○${b}-☆${n}`, kind: "3連複◎○-☆", type: "3連複", key: k, odds: fmt(comboOdds(odds, "3連複", k)) });
    }
    return out;
  });
}
