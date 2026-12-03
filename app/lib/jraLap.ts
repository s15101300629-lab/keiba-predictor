import { readdir, readFile } from "node:fs/promises";
import path from "node:path";

/**
 * JRA の「各馬ラップタイム（PDF）」を読んだもの（scripts/jra_lap/collect_lap.py → data/jra-lap/{年}.json）。
 * G1（J・G1 を除く）だけ、2026-11-29 のジャパンカップから。値はトラッキングシステムの計測（走破タイム・上がり3F は公式）。
 * 表示だけに使う（モデルの入力には入れていない）。
 */
type LapHorse = {
  finish: number | null; number: number | null; laps: (number | null)[];
  time: number | null; first3f: number | null; t1000: number | null; last4f: number | null; last3f: number | null; last2f: number | null;
  vmax_front: number | null; vmax_back: number | null;
};
type LapRace = { file: string; lap_distances: (number | null)[]; horses: LapHorse[]; checks: string[] };

export type JraLapRun = {
  raceId: string; date: string; raceName: string; distance: string; going: string;
  finish: number | null; field: number;
  lapDistances: (number | null)[]; laps: (number | null)[];
  time: number | null; first3f: number | null; t1000: number | null; last4f: number | null; last3f: number | null; last2f: number | null;
  vmaxFront: number | null; vmaxBack: number | null;
  /** 出走馬の中での順位（上がりは速い順、最高速度は速い順） */
  rank: { last3f: number | null; last2f: number | null; vmaxFront: number | null; vmaxBack: number | null };
  /** 残り600m 地点で先頭から何秒後ろか（ラップの累計から） */
  behindAt600: number | null;
  checked: boolean; // 読み取りの確かめ（ラップの和と表の集計）で食い違いがなかったレース
};

const VENUE_CODE: Record<string, string> = {
  札幌: "01", 函館: "02", 福島: "03", 新潟: "04", 東京: "05", 中山: "06", 中京: "07", 京都: "08", 阪神: "09", 小倉: "10",
};

let lapFiles: Promise<Record<string, LapRace>> | null = null;
function loadLaps(): Promise<Record<string, LapRace>> {
  lapFiles ??= (async () => {
    const dir = path.join(process.cwd(), "data", "jra-lap");
    const out: Record<string, LapRace> = {};
    const names = await readdir(dir).catch(() => [] as string[]);
    for (const name of names.filter((n) => /^\d{4}\.json$/.test(n))) {
      const data = await readFile(path.join(dir, name), "utf8").then((t) => JSON.parse(t) as Record<string, LapRace>).catch(() => ({}));
      Object.assign(out, data);
    }
    return out;
  })();
  return lapFiles;
}

/** netkeiba の戦績の1行（開催「5東京8」・日付・R）→ netkeiba の race_id */
export function raceIdOfRun(v: Record<string, string>): string | null {
  const m = (v["開催"] ?? "").match(/^(\d+)(札幌|函館|福島|新潟|東京|中山|中京|京都|阪神|小倉)(\d+)$/);
  const year = (v["日付"] ?? "").slice(0, 4);
  const r = Number(v["R"]);
  if (!m || !/^\d{4}$/.test(year) || !(r >= 1 && r <= 12)) return null;
  const pad = (x: string | number) => String(x).padStart(2, "0");
  return `${year}${VENUE_CODE[m[2]]}${pad(m[1])}${pad(m[3])}${pad(r)}`;
}

const rankOf = (values: (number | null)[], mine: number | null, smallerIsBetter: boolean) => {
  if (mine == null) return null;
  return 1 + values.filter((x) => x != null && (smallerIsBetter ? x < mine : x > mine)).length;
};

/** その馬の戦績のうち、ラップの PDF があるレース（新しい順） */
export async function jraLapRuns(performances: { values: Record<string, string> }[]): Promise<JraLapRun[]> {
  const laps = await loadLaps();
  if (!Object.keys(laps).length) return [];
  const out: JraLapRun[] = [];
  for (const p of performances) {
    const v = p.values;
    const raceId = raceIdOfRun(v);
    const race = raceId ? laps[raceId] : undefined;
    if (!race) continue;
    const me = race.horses.find((h) => h.number === Number(v["馬番"]));
    // 馬番に加えて着順も合うことを確かめる（取消・読み違いのときは出さない）
    if (!me || (/^\d+$/.test(v["着順"] ?? "") && me.finish !== Number(v["着順"]))) continue;
    // 残り600m 地点（最後の3区間の前）の、先頭との差
    const cut = me.laps.length - 3;
    const cum = (h: LapHorse) => (h.laps.length === me.laps.length && h.laps.slice(0, cut).every((x) => x != null)
      ? h.laps.slice(0, cut).reduce((a: number, x) => a + (x as number), 0) : null);
    const mine = cum(me);
    const others = race.horses.map(cum).filter((x): x is number => x != null);
    out.push({
      raceId: raceId!, date: v["日付"] ?? "", raceName: v["レース名"] ?? "", distance: v["距離"] ?? "", going: v["馬場"] ?? "",
      finish: me.finish, field: race.horses.length,
      lapDistances: race.lap_distances, laps: me.laps,
      time: me.time, first3f: me.first3f, t1000: me.t1000, last4f: me.last4f, last3f: me.last3f, last2f: me.last2f,
      vmaxFront: me.vmax_front, vmaxBack: me.vmax_back,
      rank: {
        last3f: rankOf(race.horses.map((h) => h.last3f), me.last3f, true),
        last2f: rankOf(race.horses.map((h) => h.last2f), me.last2f, true),
        vmaxFront: rankOf(race.horses.map((h) => h.vmax_front), me.vmax_front, false),
        vmaxBack: rankOf(race.horses.map((h) => h.vmax_back), me.vmax_back, false),
      },
      behindAt600: mine != null && others.length ? Math.round((mine - Math.min(...others)) * 10) / 10 : null,
      checked: race.checks.length === 0,
    });
  }
  return out;
}
