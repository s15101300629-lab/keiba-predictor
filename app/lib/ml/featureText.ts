// 「得意」「苦手」の判定（2026-12-08、依頼者の決定）。血統の説明（app/lib/pedigreeText.ts）で使う。

/** 「得意」「苦手」の基準（2026-12-08、依頼者の決定。道悪と同じ）：平均（見込み）の1.1倍以上で得意、0.9倍以下で苦手、30走未満は「データが少ない」 */
export const JUDGE_HIGH = 1.1;
export const JUDGE_LOW = 0.9;
export const JUDGE_MIN_STARTS = 30;
export function judge(ratio: number, starts: number | null, good = "得意", bad = "苦手", plain = "普通"): string {
  if (starts !== null && starts < JUDGE_MIN_STARTS) return "データが少ない";
  return ratio >= JUDGE_HIGH ? good : ratio <= JUDGE_LOW ? bad : plain;
}
