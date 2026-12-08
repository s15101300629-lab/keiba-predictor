// 血統の説明の文（観点別の「血統」。2026-12-08、依頼者の指示）。値の計算は app/lib/pedigree.ts、判定の基準は app/lib/ml/featureText.ts
import type { StallionAptitude as FullAptitude } from "@/app/lib/pedigree";
import { judge } from "@/app/lib/ml/featureText";

type StallionAptitude = Pick<FullAptitude, "heavyStarts" | "bandStartsBy" | "goingCounts">;
type PedigreeAptitude = { heavyRatio: number | null; bandRates: Record<string, number>;
  sources: { label: string; name: string | null; weight: number; aptitude: StallionAptitude }[];
};
const pct = (rate: number) => Math.round(rate * 100) + "%";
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
    out.push(`芝ダ：${j}（芝${pct(turf.rate)}・ダ${pct(dirt.rate)}）`);
  }
  // 道悪（重・不良の3着内率 ÷ 良。少ない走数は良の率に寄せた値）
  if (apt.heavyRatio != null) {
    const n = src.reduce((a, s) => a + (s.aptitude.heavyStarts ?? 0), 0);
    out.push(`道悪：${judge(apt.heavyRatio, n)}（良の${apt.heavyRatio.toFixed(2)}倍）`);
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

