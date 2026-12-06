// AI の印（◎○▲☆△消）。決め方は scripts/ml/backtest_marks.py の assign と同じ（一致テスト：scripts/ml/parity_marks.ts）。上から順に付け、1頭に印は1つ。☆△消は複数頭に付いてよい。
// 2026-12-06 から一般的な意味にそろえた（依頼者の方針。history.md「印の意味の変更と推奨馬（2026-12-06）」）。前は ◎＝勝率1位（割高なら次）、○＝残りで3着以内確率1位、▲＝勝率上位4頭で単勝の妙味が一番
// 1. ◎本命：AI の勝率（画面の勝率）1位。割高でも外さない
// 2. ○対抗：AI の勝率2位
// 3. ▲単穴：AI の勝率3位
//    ◎○▲のうち「割高」（目安の倍率 0.9 以下）の馬には expensive を付ける（画面で印の横に「割高」。1頭に印は1つなので消の代わり）
// 4. ☆：残りで、6番人気以下かつ「人気薄専用の2段目の3着以内確率 ÷ 補正した市場」が 1.2 以上（app/lib/longshot.ts。2段目が出ないときは☆なし）
// 5. △連下：残りで、AI の3着以内確率が6位以内
// 6. 消：残りで、3番人気以内かつ「割高」
// 推奨：△の中で AI の3着以内確率が一番高い1頭。5〜9番人気なら「推奨・中穴」
// 同じ確率のときは馬番の小さい順。オッズがないときは割高・☆・消・中穴なし。

export type AiMark = "◎" | "○" | "▲" | "☆" | "△" | "消";
export const AI_MARK_ORDER: AiMark[] = ["◎", "○", "▲", "☆", "△", "消"];
export type MarkInput = {
  id: string;
  num: number; // 馬番（同じ確率のときの順）
  win: number; // AI の勝率（そろえる前のモデルの出力。並びは画面の勝率と同じ）
  top3: number; // AI の3着以内確率
  ratio: number | null; // 目安の倍率（オッズがないと null）
  odds: number | null; // 単勝オッズ
  popularity: number | null;
  longshot: number | null; // 人気薄専用の2段目の倍率（6番人気以下だけ。オッズがない・2段目がないと null）
};
export type Recommend = "推奨" | "推奨・中穴";
export type MarkResult = { mark: AiMark; reason: string; expensive?: boolean; recommend?: Recommend };

export const STAR = 1.2; // data/ml/model_longshot.json の threshold と同じ
export const STAR_MIN_POP = 6;
export const EXPENSIVE = 0.9;
export const MIDDLE_POP: [number, number] = [5, 9]; // 推奨・中穴の人気の範囲

export function assignAiMarks(hs: MarkInput[], winCoef: { ai: number; market: number } | null): Map<string, MarkResult> {
  const out = new Map<string, MarkResult>();
  if (!hs.length) return out;
  const hasOdds = hs.every((h) => h.odds != null && h.ratio != null) && !!winCoef;
  const byWin = [...hs].sort((a, b) => b.win - a.win || a.num - b.num);
  const byTop3 = [...hs].sort((a, b) => b.top3 - a.top3 || a.num - b.num);
  const top3Rank = new Map(byTop3.map((h, i) => [h.id, i]));
  const free = (h: MarkInput) => !out.has(h.id);
  const expensive = (h: MarkInput) => hasOdds && h.ratio != null && h.ratio <= EXPENSIVE;

  (["◎", "○", "▲"] as const).forEach((m, i) => {
    const h = byWin[i];
    if (!h) return;
    const ex = expensive(h);
    out.set(h.id, { mark: m, reason: `AIの勝率${i + 1}位` + (ex ? `（割高：目安 ×${h.ratio!.toFixed(2)}）` : ""), ...(ex ? { expensive: true } : {}) });
  });
  if (hasOdds) {
    for (const h of hs) {
      if (free(h) && h.popularity != null && h.popularity >= STAR_MIN_POP && h.longshot != null && h.longshot >= STAR) {
        out.set(h.id, { mark: "☆", reason: `${h.popularity}番人気だが、人気薄AIでオッズの割に来やすい（×${h.longshot.toFixed(2)}）` });
      }
    }
  }
  let rec: MarkInput | null = null;
  for (const h of byTop3) {
    if (free(h) && top3Rank.get(h.id)! < 6) {
      out.set(h.id, { mark: "△", reason: `3着以内確率${top3Rank.get(h.id)! + 1}位` });
      rec ??= h; // byTop3 の順なので最初の△が推奨
    }
  }
  if (rec) {
    const mid = hasOdds && rec.popularity != null && rec.popularity >= MIDDLE_POP[0] && rec.popularity <= MIDDLE_POP[1];
    const r = out.get(rec.id)!;
    out.set(rec.id, { ...r, recommend: mid ? "推奨・中穴" : "推奨", reason: r.reason + "（△の中で一番）" });
  }
  if (hasOdds) {
    for (const h of hs) {
      if (free(h) && h.popularity != null && h.popularity <= 3 && expensive(h)) {
        out.set(h.id, { mark: "消", reason: `${h.popularity}番人気だが割高（目安 ×${h.ratio!.toFixed(2)}）` });
      }
    }
  }
  return out;
}
