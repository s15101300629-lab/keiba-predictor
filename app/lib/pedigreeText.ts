// 血統の説明の文（観点別の「血統」。2026-12-08、依頼者の指示）。値の計算は app/lib/pedigree.ts、判定の基準は app/lib/ml/featureText.ts
import type { StallionAptitude as FullAptitude } from "@/app/lib/pedigree";
import { judge, JUDGE_MIN_STARTS } from "@/app/lib/ml/featureText";

type StallionAptitude = Pick<FullAptitude, "heavyStarts" | "bandStartsBy" | "goingCounts" | "band">;
type PedigreeAptitude = { heavyRatio: number | null; bandRates: Record<string, number>;
  sources: { label: string; name: string | null; weight: number; aptitude: StallionAptitude }[];
};
const BAND_NAMES: Record<string, string> = { "-1400": "〜1400m", "-1800": "〜1800m", "-2200": "〜2200m", "-2600": "〜2600m", "2600-": "2600m〜" };

/**
 * 血統の説明（2026-12-08、依頼者の指示）：芝ダ・馬場ごと・道悪・距離を言葉で。父・母父・母母父の成績を 50:25:12.5 で平均。
 * 「得意」「苦手」は featureText.ts の judge（平均の1.1倍以上・0.9倍以下、30走未満は「データが少ない」。依頼者の決定）。
 * 距離は netkeiba の5区分のまま（依頼者の決定）。走数は3頭の合計。
 */
export function bloodlineTexts(apt: PedigreeAptitude): string[] {
  const src = apt.sources;
  // 重みつき平均の3着内率と、走数の合計
  const rateOf = (get: (a: StallionAptitude) => [number, number] | null): { rate: number; n: number } | null => {
    let sum = 0; let w = 0; let n = 0;
    for (const s of src) {
      const c = get(s.aptitude);
      if (!c || !c[0]) continue;
      sum += s.weight * (c[1] / c[0]); w += s.weight; n += c[0];
    }
    return w ? { rate: sum / w, n } : null;
  };
  const surfaceCounts = (a: StallionAptitude, sf: string): [number, number] | null => {
    const g = a.goingCounts?.[sf];
    if (!g) return null;
    let st = 0; let t3 = 0;
    for (const c of Object.values(g)) if (c) { st += c[0]; t3 += c[1]; }
    return [st, t3];
  };
  const out: string[] = [];
  // 芝とダート
  const turf = rateOf((a) => surfaceCounts(a, "芝"));
  const dirt = rateOf((a) => surfaceCounts(a, "ダート"));
  if (turf && dirt && dirt.rate > 0) {
    const r = turf.rate / dirt.rate;
    const j = judge(r, Math.min(turf.n, dirt.n), "芝が得意", "ダートが得意", "差なし");
    out.push(`芝ダ：${j}`);
  }
  // 道悪（重・不良の3着内率 ÷ 良。少ない走数は良の率に寄せた値）
  if (apt.heavyRatio != null) {
    const n = src.reduce((a, s) => a + (s.aptitude.heavyStarts ?? 0), 0);
    out.push(`道悪：${judge(apt.heavyRatio, n)}`);
  }
  // 距離（5区分）：区分の3着内率 ÷ 全区分の平均
  const bands = Object.entries(apt.bandRates);
  if (bands.length) {
    const mean = bands.reduce((a, [, r]) => a + r, 0) / bands.length;
    const nOf = (b: string) => src.reduce((a, s) => a + (s.aptitude.bandStartsBy?.[b] ?? 0), 0);
    const hasN = src.some((s) => s.aptitude.bandStartsBy);
    const good: string[] = []; const bad: string[] = []; const few: string[] = [];
    for (const [b, r] of bands) {
      const j = judge(r / mean, hasN ? nOf(b) : null);
      if (j === "得意") good.push(BAND_NAMES[b] ?? b);
      else if (j === "苦手") bad.push(BAND_NAMES[b] ?? b);
      else if (j === "データが少ない") few.push(BAND_NAMES[b] ?? b);
    }
    const verdict = [good.length ? "得意 " + good.join("・") : null, bad.length ? "苦手 " + bad.join("・") : null].filter(Boolean).join("、")
      || "得意・苦手なし";
    out.push(`距離：${verdict.replace("、", "／")}`);
  }
  return out;
}

// --- 血統の S〜D 評価（2026-12-18、依頼者の指示：「普通」などの言葉でなく S・A で。距離は今回のレースの距離区分の評価） ---
// 値は3つ（どれも今回の芝ダでの値。父・母父・母母父の産駒成績を 50:25:12.5 で平均。走数は3頭の合計）：
// - surface：今回の芝ダの3着内率 ÷ もう一方の芝ダの3着内率
// - heavy：重・不良の3着内率 ÷ 良（今までの「道悪」と同じ heavyRatio）
// - dist：今回の距離区分の3着内率 ÷ 全区分の平均（distanceFit と同じ）
// 区切りは data/ml/pedigree_grade.json（scripts/ml/pedigree_grade.ts。2026年の全出走馬の値の中で S10・A20・B40・C20・D10%）。
// 30走未満は評価なし（「データが少ない」。今までと同じ基準）
// 今回の距離区分の範囲（netkeiba の区分。1600m なら 1401〜1800m）
const BAND_RANGES: Record<string, string> = { "-1400": "〜1400m", "-1800": "1401〜1800m", "-2200": "1801〜2200m", "-2600": "2201〜2600m", "2600-": "2601m〜" };
export type BloodKey = "surface" | "heavy" | "dist";
export type BloodValue = { ratio: number; n: number };
export type BloodGradeCuts = Record<string, Record<BloodKey, { S: number; A: number; B: number; C: number }>>;

export function bloodlineValues(apt: PedigreeAptitude, surface: string): Record<BloodKey, BloodValue | null> & { band: string | null } {
  const src = apt.sources;
  const rateOf = (sf: string) => {
    let sum = 0; let w = 0; let n = 0;
    for (const s of src) {
      const g = s.aptitude.goingCounts?.[sf];
      if (!g) continue;
      let st = 0; let t3 = 0;
      for (const c of Object.values(g)) if (c) { st += c[0]; t3 += c[1]; }
      if (!st) continue;
      sum += s.weight * (t3 / st); w += s.weight; n += st;
    }
    return w ? { rate: sum / w, n } : null;
  };
  const other = surface === "芝" ? "ダート" : "芝";
  const a = rateOf(surface); const b = rateOf(other);
  const surfaceV = a && b && b.rate > 0 ? { ratio: a.rate / b.rate, n: Math.min(a.n, b.n) } : null;
  const heavyV = apt.heavyRatio != null ? { ratio: apt.heavyRatio, n: src.reduce((x, s) => x + (s.aptitude.heavyStarts ?? 0), 0) } : null;
  const band = src.find((s) => s.aptitude.band)?.aptitude.band ?? null;
  const vals = Object.values(apt.bandRates);
  const mean = vals.length ? vals.reduce((x, y) => x + y, 0) / vals.length : 0;
  const distV = band && apt.bandRates[band] !== undefined && mean > 0
    ? { ratio: apt.bandRates[band] / mean, n: src.reduce((x, s) => x + (s.aptitude.bandStartsBy?.[band] ?? 0), 0) } : null;
  return { surface: surfaceV, heavy: heavyV, dist: distV, band };
}

export function bloodGrade(v: BloodValue | null, cut: { S: number; A: number; B: number; C: number } | undefined): string | null {
  if (!v || !cut) return null;
  if (v.n < JUDGE_MIN_STARTS) return "データが少ない";
  return v.ratio >= cut.S ? "S" : v.ratio >= cut.A ? "A" : v.ratio >= cut.B ? "B" : v.ratio >= cut.C ? "C" : "D";
}

/** 画面の文（S〜D）。区切りがない芝ダ（障害など）は今までの言葉の文 */
export function bloodlineGradeTexts(apt: PedigreeAptitude, surface: string | null, cuts: BloodGradeCuts): string[] {
  const c = surface ? cuts[surface] : undefined;
  if (!surface || !c) return bloodlineTexts(apt);
  const v = bloodlineValues(apt, surface);
  const out: string[] = [];
  const sg = bloodGrade(v.surface, c.surface);
  if (sg) out.push(`${surface}：${sg}`);
  const hg = bloodGrade(v.heavy, c.heavy);
  if (hg) out.push(`道悪：${hg}`);
  const dg = bloodGrade(v.dist, c.dist);
  if (dg) out.push(`距離（${BAND_RANGES[v.band ?? ""] ?? v.band}）：${dg}`);
  return out;
}
