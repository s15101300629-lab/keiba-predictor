// 厩舎コメントの評価の印（netkeiba の会員向けのページ。新馬戦と特別レースだけ）の読み取りと特徴量。本文は使わない。
// 読み取りは scripts/ml/collect_comments.py の parse、計算は scripts/ml/comment_feats.py と同じ定義（一致テスト scripts/ml/parity_comment.ts）

export type CommentMark = { umaban: number; horse_id: string | null; mark: number | null };
// marks：印 → [出走数, 3着以内]、total：コメントのあるレースの出走馬全部、prev：馬の ID → 前回の印の率
export type CommentState = { marks: Record<string, [number, number]>; total: [number, number]; prev: Record<string, number> };

const MARK_K = 50;

const count = (html: string) => html.split('class="Comment_Cell"').length - 1;

/** まだ公開されていない（対象のレースで、表がなく「公開予定です」と出ている）. */
export const commentsPending = (html: string) => count(html) === 0 && html.includes("公開予定です");

/** 厩舎コメントのページ → 馬ごとの印。読めない行があれば例外. */
export function parseCommentMarks(page: string): CommentMark[] {
  const html = page.replace(/<!--[\s\S]*?-->/g, "");
  const out: CommentMark[] = [];
  for (const [, row] of html.matchAll(/<tr[^>]*>([\s\S]*?)<\/tr>/g)) {
    if (!row.includes('class="Comment_Cell"')) continue;
    const umaban = row.match(/<td[^>]*class="Waku"[^>]*>\s*(\d+)/)?.[1];
    const mark = row.match(/Icon_Mark_(\d+)/)?.[1];
    if (umaban) {
      out.push({ umaban: Number(umaban), mark: mark ? Number(mark) : null,
        horse_id: row.match(/class="Horse_Name">\s*<a href="[^"]*\/horse\/(\w+)"[^>]*>[^<]+<\/a>/)?.[1] ?? null });
    }
  }
  if (out.length !== count(html)) throw new Error(`コメントの欄 ${count(html)} に対して読めたのは ${out.length}`);
  return out;
}

/** 1レースの 馬番 → CM_FEATURES（training.ts）の値。runners：出走馬（取消・除外を除く）の馬番. */
export function commentFeatures(state: CommentState, horses: CommentMark[], runners: number[]): Map<number, Record<string, number>> {
  const out = new Map<number, Record<string, number>>();
  if (!horses.length) return out;
  const by = new Map(horses.map((h) => [h.umaban, h]));
  for (const n of runners) {
    const h = by.get(n);
    const [c, t] = state.marks[String(h?.mark)] ?? [0, 0];
    const v = h?.mark == null || !state.total[0] ? NaN : (t + MARK_K * state.total[1] / state.total[0]) / (c + MARK_K);
    out.set(n, { cm_mark_rate: v, cm_mark_prev_diff: v - ((h?.horse_id ? state.prev[h.horse_id] : undefined) ?? NaN) });
  }
  const ok = [...out.values()].map((f) => f.cm_mark_rate).filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
  let sum = 0;
  for (const x of ok) sum += x;
  const m = ok.length ? sum / ok.length : NaN;
  for (const f of out.values()) {
    const v = f.cm_mark_rate;
    f.cm_mark_rel = v - m;
    f.cm_mark_rank = Number.isNaN(v) ? NaN : (ok.filter((x) => x > v).length + 1) / ok.length;
  }
  return out;
}
