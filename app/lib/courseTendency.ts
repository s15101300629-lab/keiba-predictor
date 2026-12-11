// コース傾向（脚質・枠番）。scripts/ml/course_tendency.py が書き出す data/ml/course_tendency.json から、
// レースの月より前の分を足して出す（表示だけ。予測には使わない。2026-12-10 依頼者の指示）。
// 指数＝3着以内 ÷ 期待数（3/頭数の合計）×100。100 が頭数をならした平均。
// 少ないときの扱い：指数は比べる区分（全国の同じ芝ダ・距離帯）の値に、期待数 SHRINK 分だけ寄せる。
// 「このコースの特徴」は、比べる区分との差が偶然の範囲（|z| < Z_FLAG）を超えたものだけ。

export type TendencyFile = {
  lastDate: string; styles: string[];
  // 後ろの3列（1着・1着の期待数×1000・分散×1000）は 2026-12-11 から。古いファイルにはない
  courses: Record<string, [number, number, number, number, number, number, number, number?, number?, number?][]>;
};

export type TendencyItem = {
  label: string; starts: number; top3: number;
  index: number | null; // 寄せた後の指数（このコース）
  baseIndex: number | null; // 比べる区分（全国の同じ芝ダ・距離帯）の指数
  diff: "plus" | "minus" | null; // 比べる区分との差が偶然の範囲を超えたとき
  winIndex: number | null; // 1着の指数（3着以内と同じ寄せ方。1着の数がないファイルでは null）
};

export type CourseTendency = {
  course: string; // 表示名（京都 芝2200m 外回り）
  base: string; // 比べる区分（芝 1900〜2200m）
  races: number; // このコースのレース数
  from: string; until: string; // 集計した期間（YYYY-MM）
  fewData: boolean; // このコースの走が少ない（MIN_STARTS 未満）→ 画面は比べる区分を主に出す
  styles: TendencyItem[]; frames: TendencyItem[];
  sides: TendencyItem[]; // 内枠（1〜4枠）・外枠（5〜8枠）。2026-12-10 依頼者「外枠か内枠かも出したい」
  // 内外の判定（2026-12-11 依頼者「勝率と3着以内の両方で見て」）：両方の指数で同じ側が上ならその側、食い違えば「差なし」
  sideVerdict: "内枠" | "外枠" | "差なし" | null;
};

const SHRINK = 10;
// 12区分（脚質4・枠8）を同時に見るので、偶然の当たりを抑えて 1区分 0.5%（両側）の線にする（全体で約6%）
const Z_FLAG = 2.81;
const MIN_STARTS = 300;
const BANDS: [number, number, string][] = [[0, 1400, "〜1400m"], [1401, 1800, "1500〜1800m"], [1801, 2200, "1900〜2200m"], [2201, 9999, "2300m〜"]];
const bandOf = (d: number) => BANDS.findIndex(([lo, hi]) => d >= lo && d <= hi);

type Cell = [number, number, number, number, number, number]; // 走, 3着以内, 期待数, 分散, 1着, 1着の期待数

function sumCells(file: TendencyFile, keys: string[], beforeYm: number) {
  const t = new Map<string, Cell>();
  let minYm = Infinity, maxYm = 0;
  for (const k of keys) for (const [ym, kind, idx, n, o, e, v, w, we] of file.courses[k] ?? []) {
    if (ym >= beforeYm) continue;
    const c = t.get(kind + "-" + idx) ?? [0, 0, 0, 0, 0, 0];
    c[0] += n; c[1] += o; c[2] += e / 1000; c[3] += v / 1000; c[4] += w ?? 0; c[5] += (we ?? 0) / 1000;
    t.set(kind + "-" + idx, c);
    minYm = Math.min(minYm, ym); maxYm = Math.max(maxYm, ym);
  }
  return { t, minYm, maxYm };
}

const ymText = (ym: number) => String(ym).slice(0, 4) + "-" + String(ym).slice(4);

export function courseTendency(file: TendencyFile, cond: {
  venue: string | null; surface: string | null; distanceMeters: number | null; direction: string | null; courseLayout: string | null; date: string | null;
}): CourseTendency | null {
  const { venue, surface, distanceMeters: dist, date } = cond;
  if (!venue || (surface !== "芝" && surface !== "ダート") || !dist || !date) return null;
  const layout = cond.courseLayout === "外回り" ? "外" : cond.direction === "直線" ? "直線" : "";
  const prefix = `${venue}-${surface}-${dist}-`;
  const exact = prefix + layout;
  // 内外が成績表と合わないときは、同じ競馬場・芝ダ・距離をまとめる
  const keys = file.courses[exact] ? [exact] : Object.keys(file.courses).filter((k) => k.startsWith(prefix));
  const band = bandOf(dist);
  const baseKeys = Object.keys(file.courses).filter((k) => {
    const [, s, d] = k.split("-");
    return s === surface && bandOf(Number(d)) === band;
  });
  const beforeYm = Number(date.slice(0, 4) + date.slice(5, 7));
  const own = sumCells(file, keys, beforeYm);
  const base = sumCells(file, baseKeys, beforeYm);
  if (!base.t.size) return null;

  const cellOf = (t: Map<string, Cell>, kind: number, idxs: number[]): Cell => idxs.reduce<Cell>((sum, idx) => {
    const c = t.get(kind + "-" + idx) ?? [0, 0, 0, 0, 0, 0];
    return [sum[0] + c[0], sum[1] + c[1], sum[2] + c[2], sum[3] + c[3], sum[4] + c[4], sum[5] + c[5]];
  }, [0, 0, 0, 0, 0, 0]);
  const item = (kind: number, idx: number | number[], label: string): TendencyItem => {
    const idxs = Array.isArray(idx) ? idx : [idx];
    const [n, o, e, v, w, we] = cellOf(own.t, kind, idxs);
    const [, bo, be, , bw, bwe] = cellOf(base.t, kind, idxs);
    const rb = be > 0 ? bo / be : null;
    const index = rb != null ? (o + SHRINK * rb) / (e + SHRINK) * 100 : null;
    const z = rb != null && v > 0 ? (o - rb * e) / Math.sqrt(rb * v) : 0;
    // 1着の指数：3着以内と同じく、全国の同じ区分へ1着の期待数 SHRINK 分だけ寄せる
    const rwb = bwe > 0 ? bw / bwe : null;
    const winIndex = rwb != null ? (w + SHRINK * rwb) / (we + SHRINK) * 100 : null;
    return { label, starts: n, top3: o, index, winIndex, baseIndex: rb != null ? rb * 100 : null, diff: z >= Z_FLAG ? "plus" : z <= -Z_FLAG ? "minus" : null };
  };
  const styles = file.styles.map((s, i) => item(0, i, s));
  const frames = Array.from({ length: 8 }, (_, i) => item(1, i + 1, i + 1 + "枠"));
  const sides = [item(1, [1, 2, 3, 4], "内枠"), item(1, [5, 6, 7, 8], "外枠")];
  const [inner, outer] = sides;
  const sideVerdict = inner.index == null || outer.index == null || inner.winIndex == null || outer.winIndex == null ? null
    : inner.index > outer.index && inner.winIndex > outer.winIndex ? "内枠"
    : outer.index > inner.index && outer.winIndex > inner.winIndex ? "外枠" : "差なし";
  const frameStarts = frames.reduce((s, f) => s + f.starts, 0);
  const layoutText = layout === "外" ? " 外回り" : layout === "直線" ? " 直線" : cond.courseLayout === "内回り" ? " 内回り" : "";
  return {
    course: `${venue} ${surface}${dist}m${keys.length === 1 ? layoutText : ""}`,
    base: `全国の${surface} ${BANDS[band][2]}`,
    races: own.t.get("2-0")?.[0] ?? 0,
    from: own.t.size ? ymText(own.minYm) : ymText(base.minYm), until: own.t.size ? ymText(own.maxYm) : ymText(base.maxYm),
    fewData: frameStarts < MIN_STARTS,
    styles, frames, sides, sideVerdict,
  };
}
