/**
 * レースの距離区分（表示だけ。予測には使わない）。2026-12-11 依頼者「距離によって区分けがあると思うからそれに沿って」。
 * SMILE 区分（JRA が国際レーティングで使う区分）：S 〜1300m・M 1301〜1899m・I 1900〜2100m・L 2101〜2700m・E 2701m〜
 */
export type DistanceCategory = { code: string; label: string; range: string };

const CATEGORIES: { upper: number; code: string; label: string; range: string }[] = [
  { upper: 1300, code: "S", label: "スプリント", range: "〜1300m" },
  { upper: 1899, code: "M", label: "マイル", range: "1301〜1899m" },
  { upper: 2100, code: "I", label: "中距離", range: "1900〜2100m" },
  { upper: 2700, code: "L", label: "長距離", range: "2101〜2700m" },
  { upper: Infinity, code: "E", label: "超長距離", range: "2701m〜" },
];

export function distanceCategory(meters: number | null | undefined): DistanceCategory | null {
  if (meters == null || !Number.isFinite(meters) || meters <= 0) return null;
  const c = CATEGORIES.find((x) => meters <= x.upper)!;
  return { code: c.code, label: c.label, range: c.range };
}
