// 重賞の格（G1・G2・G3）の見分け方。トップのレース一覧の札（app/api/race-list）と、レース詳細（app/api/races/[raceId]）の両方がこれを使う（2026-12-05）。
// J・G（障害の重賞）は AI の予測の対象外（平地だけ）なので、買い目は出ない。
export function parseGrade(title: string): string | null {
  const normalized = title
    .replace(/Ｇ/g, "G")
    .replace(/[Ⅰ１]/g, "1")
    .replace(/[Ⅱ２]/g, "2")
    .replace(/[Ⅲ３]/g, "3")
    .replace(/\s+/g, "");
  const match = normalized.match(/G([123])/i);
  return match ? `G${match[1]}` : null;
}
