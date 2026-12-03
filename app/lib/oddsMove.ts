// 人気の急な変化（2026-12-01、依頼者の指示）。odds_snapshots の「一番早く取ったオッズ」と「一番新しいオッズ」の、
// 単勝オッズから出した勝つ確率（1/オッズ を出走馬で合計1にそろえたもの）を比べる。
// オッズのままだと、人気薄は少しのお金で大きく動き、見かけの変化が大きすぎるので確率で比べる。
// AI の確率・印・買い目には混ぜない（データがたまってから別に検証する）。

// ↓ 基準（仮の値）。4週間データがたまったら、急上昇・急降下の馬の3着内率を市場の見積もりと比べて、依頼者が決め直す
export const ODDS_MOVE_RULES = {
  upRatio: 1.3,     // 急上昇：確率が 1.3倍以上
  upPoints: 0.01,   //        かつ 1ポイント（0.01）以上上がった
  downRatio: 0.7,   // 急降下：確率が 0.7倍以下
  downPoints: 0.01, //        かつ 1ポイント以上下がった
} as const;

export type WinOdds = Record<string, { min: number; max?: number | null }>;
export type OddsMove = {
  kind: "up" | "down";
  from: number; to: number;             // 確率（0〜1）
  fromOdds: number; toOdds: number;     // 参考：単勝オッズ
  fromAt: string; toAt: string;         // 取った時刻（日本時間の表記 "2026-11-29 15:30:12"）
  fromSource: string; toSource: string;
};

/** 単勝オッズ → 勝つ確率（1/オッズ を合計1にそろえる）。キーは馬番 */
export function winProbs(win: WinOdds): Record<string, number> {
  const inv = Object.entries(win).filter(([, o]) => o && o.min > 0).map(([k, o]) => [k, 1 / o.min] as const);
  const sum = inv.reduce((a, [, v]) => a + v, 0);
  return sum > 0 ? Object.fromEntries(inv.map(([k, v]) => [k, v / sum])) : {};
}

export function classifyMove(from: number, to: number, rules = ODDS_MOVE_RULES): "up" | "down" | null {
  if (from <= 0) return null;
  if (to / from >= rules.upRatio && to - from >= rules.upPoints) return "up";
  if (to / from <= rules.downRatio && from - to >= rules.downPoints) return "down";
  return null;
}

type Snap = { fetched_at: string; fetched_at_jst: string; source: string; win: WinOdds | null };

/** 一番早い行と一番新しい行（単勝がある行だけ）を比べ、印が付く馬だけを返す。キーは馬番 */
export function computeOddsMoves(rows: Snap[]): Record<string, OddsMove> {
  const ok = rows.filter((r) => r.win && Object.keys(r.win).length > 0)
    .sort((a, b) => Date.parse(a.fetched_at) - Date.parse(b.fetched_at));
  if (ok.length < 2) return {};
  const first = ok[0], last = ok[ok.length - 1];
  if (first.fetched_at === last.fetched_at) return {};
  const p0 = winProbs(first.win!), p1 = winProbs(last.win!);
  const out: Record<string, OddsMove> = {};
  for (const k of Object.keys(p0)) {
    if (!(k in p1)) continue; // 取消などで片方にしかいない馬は比べない
    const kind = classifyMove(p0[k], p1[k]);
    if (!kind) continue;
    out[k] = {
      kind, from: p0[k], to: p1[k], fromOdds: first.win![k].min, toOdds: last.win![k].min,
      fromAt: first.fetched_at_jst, toAt: last.fetched_at_jst, fromSource: first.source, toSource: last.source,
    };
  }
  return out;
}
