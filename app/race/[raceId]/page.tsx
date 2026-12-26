"use client";
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { JraLapRun } from "@/app/lib/jraLap";
import { BusyOverlay, LoadingScreen } from "@/app/components/LoadingScreen";
import { type BetType } from "@/app/lib/bets";
import { AI_MARK_ORDER, assignAiMarks, type AiMark } from "@/app/lib/marks";
import type { OddsMove } from "@/app/lib/oddsMove";
import type { CourseTendency } from "@/app/lib/courseTendency";
import type { MarkBetType } from "@/app/lib/markBets";
import { betLists, comboOdds, HIGH_PROB, horseOddsOf, isGradedRace, planBets, planMarks, raceConfidence, starTickets, type RaceConfidence } from "@/app/lib/raceBets";
import { useParams } from "next/navigation";
import { valueLabels, type ValueModel, type ValueResult } from "@/app/lib/market";
import { BIG_GROUPS, SHAP_GROUPS, subGroupsOf } from "@/app/lib/ml/shapGroups";
import { bloodlineGradeTexts, type BloodGradeCuts } from "@/app/lib/pedigreeText";
import pedigreeGrade from "@/data/ml/pedigree_grade.json";
import { distanceCategory } from "@/app/lib/distanceCategory";
import { ConfidenceBadge, saveConfidence } from "@/app/components/ConfidenceBadge";

type Conditions = {
  raceName: string | null; date: string | null; venue: string | null;
  raceNumber: number | null; startTime: string | null; surface: string | null;
  distanceMeters: number | null; direction: string | null; courseLayout: string | null;
  courseLetter: string | null; weather: string | null; weatherForecast?: boolean; conditionSource?: string; going: string | null;
  raceClass?: string | null;
  grade?: string | null; // G1・G2・G3（トップの札と同じ parseGrade。重賞でなければ null）
};
type Entry = {
  frameNumber: number | null; horseNumber: number | null; sexAge: string | null;
  carriedWeight: number | null; jockey: string | null; trainer: string | null;
  bodyWeight: number | null; popularity: number | null;
  oddsKey?: number | null; // netkeiba のオッズの番号。枠順の確定前は仮の番号（予想オッズはこれで返る）
};
// オッズと結び付ける番号：馬番、枠順の確定前は netkeiba の仮の番号
const oddsNum = (e: Entry | null | undefined): number | null => e?.horseNumber ?? e?.oddsKey ?? null;
type PerformanceStats = {
  parsedStarts: number; wins: number; top3: number; averageFinish: number | null;
  gradedStarts: number; gradedWins: number;
  sameVenueStarts: number; sameVenueTop3: number;
  sameVenueSurfaceStarts: number; sameVenueSurfaceTop3: number;
  similarDistanceStarts: number; similarDistanceTop3: number;
  sameGoingStarts: number; sameGoingTop3: number;
  positionStarts: number; positionGainTotal: number;
  positionForwardStarts: number; positionForwardTop3: number;
  goingUsed?: string | null;
  top2?: number; gradedTop2?: number; gradedTop3?: number;
  sameVenueSurfaceWins?: number; sameVenueSurfaceTop2?: number;
  similarDistanceWins?: number; similarDistanceTop2?: number; sameGoingWins?: number; sameGoingTop2?: number;
};
type CourseFrame = { starts: number; top3: number; courseStarts: number; courseTop3: number; years: string[] } | null;
type Pedigree = {
  sire: string | null; sireId: string | null; sireLine: string | null;
  dam: string | null; damId: string | null;
  damsire: string | null; damsireId: string | null; damdam: string | null;
  ancestors: { position: string; generation: number; name: string; horseId: string | null; country: string | null }[];
  crosses: { name: string; percentage: number | null; generations: string }[];
};
type StallionAptitude = {
  heavyRatio: number | null; heavyStarts: number; bandRates: Record<string, number>;
  band: string | null; bandStarts: number; bandTop3: number;
  bandStartsBy?: Record<string, number>;
  goingCounts?: Record<string, Partial<Record<"良" | "稍重" | "重" | "不良", [number, number]>>>;
};
type PedigreeAptitude = {
  sources: { label: string; name: string | null; weight: number; aptitude: StallionAptitude }[];
  heavyRatio: number | null; heavyLabel: string | null;
  bandRates: Record<string, number>; distanceType: string | null;
  conditionRate: number | null; deviation: number | null;
};
type FormRun = {
  date: string; race: string; finish: number | null; field: number | null;
  timeDiff: number | null; agari: number | null; raceLast3f: number | null; score: number;
};
type JockeyYear = { n: number; top3: number; venueN: number; venueTop3: number; courseN: number; courseTop3: number };
type PaceInfo = {
  style: string | null; posFirstMean: number | null; nigeRate: number | null;
  highPace: { n: number; top3: number | null }; slowPace: { n: number; top3: number | null }; relPosRank: number | null;
};
type Extras = {
  prizeRatioLast: number | null; distChange: number | null; surfaceChange: number | null;
  weightChange: number | null; jockeyChange: number | null;
  tidxMean5: number | null; tidxBest5: number | null; wakuCourseN: number; wakuCourseDiff: number | null;
};
type Prediction = {
  ability?: { ab: number | null; agari: number | null; cond: number | null; early?: number | null };
  lapType?: { type: string; accel: number; last4: number; runs: number; pre: number; fin: number } | null;
  pace?: PaceInfo;
  extras?: Extras;
  trainerName?: string | null;
  trainer?: { n: number; top3: number; venueN: number; venueTop3: number };
  probability: number; baseProbability: number; pedigreeIncluded: boolean;
  winProbability?: number | null; top2Probability?: number | null; baseWinProbability?: number | null;
  inputRow?: (number | null)[]; // 人気薄専用の2段目（☆）の入力
  // 各観点（SHAP）。points：AIスコアの点（全観点を足すと AIスコア − 50。app/lib/ml/shapGroups.ts の scorePoints）
  shapGroups?: { group: string; phi: number; points?: number; top: { label: string; rank?: number; total?: number; text?: string }[]; note?: string; grade?: string }[];
  rank: number; modelFormDeviation: number | null; priorRuns: number; overseasRuns?: number; narRuns?: number; training?: { rank: string | null; critic: string | null } | null;
  // 外国馬（海外の厩舎）：埋めた項目（estimated）・その値（values）・学習データの外国馬の走の数（2026-11-26）
  foreign?: { estimated: string[]; trainingRuns: number | null; values: Record<string, number | null> } | null;
  heavyNote: {
    applied: boolean; show: boolean; label: string | null; ratio: number;
    before: number; after: number; goingKnown: boolean; beta: number;
    going: string | null; goingAssumedByUser: boolean;
  } | null;
  jockeyName: string | null; jockey: JockeyYear;
};
type MlSummary = {
  pace?: { nigeCandidates: number; frontRunners: number; frontRatio: number; expected: string } | null;
  status: "available" | "unavailable"; dataUntil?: string; goingAssumed?: boolean; pedigreeIncluded?: boolean; bodyWeightAssumed?: boolean;
  raceInTraining?: boolean;
  goingSource?: "announced" | "user" | "default";
  goingChangeable?: boolean; // 想定の馬場を選べる（未発表か、開催日の前）
  announcedGoing?: string | null; // JRA が発表した馬場（開催日の前なら前日発表）
  metrics?: { auc: number; raceTop3Hit: number; testYear: string };
  valueModel?: ValueModel | null;
  longshotReady?: boolean;
  marksEvidence?: MarksEvidence | null;
  betsEvidence?: BetsEvidence | null;
  betsSkipClasses?: string[] | null;
  betsExtras?: Record<string, Record<string, { points: number; hit_rate: number; roi: number }>> | null;
  highProbEvidence?: { year: string; types: Record<string, { hit: number; roi: number }> } | null; // 「確率が高い」の過去成績（data/ml/high_prob_bets.json、2023年）
};
type BetsEvidence = Record<string, Record<string, { points_per_race: number; hit_rate: number; roi: number } | null>>;
type MarkStats = { n: number; win_rate?: number; top3_rate?: number; win_roi?: number; place_roi?: number; place_roi_market_matched?: number };
// 年 → 印ごとの成績（marks_backtest.json。2026-12-06 からの決め方）。recommend：推奨の△、triangleOther：推奨以外の△
type MarksEvidence = Record<string, { marks: Record<string, MarkStats>; popLe3: MarkStats; recommend?: MarkStats; triangleOther?: MarkStats }>;
type Horse = {
  horseId: string; name: string; status: string; raceEntry: Entry | null;
  pedigree?: Pedigree | null;
  prediction?: Prediction | null;
  form?: { runs: FormRun[]; raw: number | null; deviation: number | null } | null;
  pedigreeAptitude?: PedigreeAptitude | null;
  profile: { label: string; value: string }[] | null;
  performances: { values: Record<string, string> }[]; historyReturned: number;
  jraLaps?: JraLapRun[];
  performanceStats?: PerformanceStats;
  courseFrame?: CourseFrame;
};
type ResponseData = {
  ok: boolean; raceId: string; raceConditions: Conditions; horseCount: number;
  completeCount: number; partialCount: number; failedCount: number;
  warnings?: string[]; // 取れなかった外部のページ（欠けたまま計算した分）。2026-12-07
  courseTendency?: CourseTendency | null; // コース傾向（向く脚質だけ出す。表示だけ）。2026-12-10
  results: Horse[]; error?: string; ml?: MlSummary;
};
type CachedRace = { savedAt: number; data: ResponseData };
type OddsMap = Record<string, { min: number; max: number | null }>;
type OddsData = { ok: boolean; raceId?: string; fetchedAt: string; officialTime: string | null; errors: string[]; status?: string | null;
  drawn?: boolean; // 取ったときに枠順が確定していたか（確定前の番号は仮の番号なので、確定後は使わない）
  win: OddsMap; place: OddsMap; umaren: OddsMap; wide: OddsMap; trio: OddsMap; trifecta: OddsMap };
type HorseOdds = { win: number | null; place: { min: number; max: number | null } | null; popularity: number | null };
type FactorScore = { label: string; score: number; starts: number; rate: number; rank: number; rankedCount: number };
type CategoryRank = { label: string; rank: number | null; total: number; detail: string; score?: number; points?: number; type?: string | null;
  sub?: CategoryRank[] }; // sub：大きなまとまり（能力指数・レース相性など）の中の細かい観点

// ラップ（2026-12-03、依頼者の指示）：観点ではなく出馬表の近5走にタイム・上がり3F と、200m あたりのタイム（上がりの前 → 上がり3F）で出す。型の名前は出さない
const lapTimeText = (p: Prediction | null | undefined) => p?.lapType && p.lapType.pre > 0 && p.lapType.fin > 0
  ? `近${p.lapType.runs}走平均の200mあたり：上がりの前 ${p.lapType.pre.toFixed(2)}秒 → 上がり3F ${p.lapType.fin.toFixed(2)}秒`
  : null;
const typeOf = (group: string, p: Prediction) => (group === "展開" ? p.pace?.style ?? null : null);

const CLIENT_CACHE_TTL_MS = 5 * 60 * 1000;
// モデルが変わったら（再学習）保存済みの AI 予想を使わない。キーにモデルの版を入れる（next.config.ts）
const cacheKey = (id: string) => "keiba-race-detail-v7:" + (process.env.NEXT_PUBLIC_MODEL_VERSION ?? "") + ":" + id;
const marksCacheKey = (id: string) => "keiba-race-marks-v1:" + id;
const oddsCacheKey = (id: string) => "keiba-race-odds-v1:" + id;
// 取り直す前のオッズ（集計時刻が今と違う、一つ前の分）。取り直しの前後の差を出すのに使う
const prevOddsCacheKey = (id: string) => "keiba-race-odds-prev-v1:" + id;
const MARK_OPTIONS = ["", "◎", "○", "▲", "△", "☆", "注", "消"];

// 端末に保存する。容量（Safari は約5MB）がいっぱいで保存できないときは、ほかのレース・古いモデルの版のレース詳細とオッズを消して1回だけやり直す。
// 前は消す仕組みがなく、いくつかレースを開くと保存が黙って失敗し、取り直す前のオッズが残らなかった（2026-12-20 朝日杯FS で「前」が出なかった）。自分の印は消さない
function storeItem(key: string, value: string, raceId: string) {
  try { window.localStorage.setItem(key, value); return; } catch { /* 下で空けてやり直す */ }
  try {
    const keep = [cacheKey(raceId), oddsCacheKey(raceId), prevOddsCacheKey(raceId)];
    const stale = Object.keys(window.localStorage).filter((k) =>
      (k.startsWith("keiba-race-detail-") || k.startsWith("keiba-race-odds-")) && !keep.includes(k));
    for (const k of stale) window.localStorage.removeItem(k);
    window.localStorage.setItem(key, value);
  } catch { /* 保存できない場合も画面表示は継続する */ }
}

function readMarks(id: string): Record<string, string> {
  try {
    const raw = window.localStorage.getItem(marksCacheKey(id));
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const validEntries: [string, string][] = Object.entries(parsed).filter(
      (entry): entry is [string, string] =>
        typeof entry[1] === "string" && MARK_OPTIONS.includes(entry[1])
    );
    return Object.fromEntries(validEntries);
  } catch { return {}; }
}
function saveMarks(id: string, marks: Record<string, string>) {
  try { window.localStorage.setItem(marksCacheKey(id), JSON.stringify(marks)); }
  catch { /* 保存できない場合も画面操作は継続する */ }
}
// 取得したオッズは端末に保存し、タブやページを移っても消えないようにする（「オッズを取得」で毎回取り直す）
function readCachedOdds(id: string): OddsData | null {
  try {
    const raw = window.localStorage.getItem(oddsCacheKey(id));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as OddsData;
    return parsed && parsed.ok && parsed.win && typeof parsed.fetchedAt === "string" ? parsed : null;
  } catch { return null; }
}
function saveCachedOdds(id: string, odds: OddsData) {
  storeItem(oddsCacheKey(id), JSON.stringify(odds), id);
}
function readPrevOdds(id: string): OddsData | null {
  try {
    const raw = window.localStorage.getItem(prevOddsCacheKey(id));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as OddsData;
    return parsed && parsed.ok && parsed.win && typeof parsed.fetchedAt === "string" ? parsed : null;
  } catch { return null; }
}
function savePrevOdds(id: string, odds: OddsData) {
  storeItem(prevOddsCacheKey(id), JSON.stringify(odds), id);
}
/** 取り直したとき、前の分を「前のオッズ」にするか。単勝が変わっていて、枠順の確定前後が同じで、どちらも発売前の予想オッズでないときだけ
 * （同じオッズを取り直しても、前の「前のオッズ」を残す。集計時刻は見ない＝2026-12-20 朝日杯FS で出なかったため） */
function shouldKeepAsPrev(before: OddsData | null, after: OddsData): before is OddsData {
  if (!before || (before.drawn ?? true) !== (after.drawn ?? true)) return false;
  if (before.status === "yoso" || after.status === "yoso") return false;
  const keys = new Set([...Object.keys(before.win), ...Object.keys(after.win)]);
  return [...keys].some((k) => before.win[k]?.min !== after.win[k]?.min);
}
// 前のオッズ（出馬表・予想結果のオッズの下に「前 12.3」。変わっていなければ出さない。2026-12-20 依頼者「オッズの数字の下に前のオッズの数字を出すだけ」）
function PrevOdds({ now, prev }: { now: HorseOdds | null; prev?: HorseOdds | null }) {
  if (now?.win == null || prev?.win == null || prev.win === now.win) return null;
  return <small>前 {prev.win.toFixed(1)}</small>;
}
function formatSavedAt(ms: number): string {
  return new Intl.DateTimeFormat("ja-JP", { timeZone: "Asia/Tokyo", month: "numeric", day: "numeric",
    hour: "2-digit", minute: "2-digit" }).format(new Date(ms));
}
function readCachedRace(id: string): CachedRace | null {
  try {
    const raw = window.localStorage.getItem(cacheKey(id));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as CachedRace;
    if (!parsed || typeof parsed.savedAt !== "number" || !parsed.data ||
      parsed.data.raceId !== id || !parsed.data.raceConditions ||
      !Array.isArray(parsed.data.results)) return null;
    return parsed;
  } catch { return null; }
}
function saveCachedRace(id: string, data: ResponseData, savedAt: number) {
  storeItem(cacheKey(id), JSON.stringify({ savedAt, data }), id);
}
function display(value: string | number | null | undefined) {
  return value === null || value === undefined || value === "" ? "" : String(value);
}
function displayBodyWeight(horse: Horse, raceDate: string | null): number | null {
  if (horse.raceEntry?.bodyWeight != null) return horse.raceEntry.bodyWeight;
  let best: { date: string; weight: number } | null = null;
  for (const run of horse.performances ?? []) {
    const date = (run.values["日付"] ?? "").replace(/\//g, "-");
    const match = (run.values["馬体重"] ?? "").match(/^\s*(\d{3})/);
    if (!match || !date || !raceDate || date >= raceDate) continue;
    if (!best || date > best.date) best = { date, weight: Number(match[1]) };
  }
  return best?.weight ?? null;
}
function formatRaceDate(date: string | null) {
  const m = date?.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  if (!m) return display(date);
  const weekday = ["日", "月", "火", "水", "木", "金", "土"][new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])).getUTCDay()];
  return `${+m[2]}/${+m[3]}（${weekday}）`;
}
// 取得した時刻（秒まで。同じ分に押しても取り直したと分かるように）と、netkeiba のオッズの集計時刻（○時○分時点）
function formatOddsFetchedAt(timestamp: string | null, officialTime: string | null = null) {
  if (!timestamp) return "オッズ未取得";
  const fetched = "オッズ取得：" + new Date(timestamp).toLocaleString("ja-JP", {
    timeZone: "Asia/Tokyo", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
  const hm = officialTime?.match(/(\d{1,2}):(\d{2})(?::\d{2})?\s*$/);
  return fetched + (hm ? `（${Number(hm[1])}:${hm[2]} 時点のオッズ）` : "");
}

// 今年の騎手成績: 同じ競馬場の3着内率を、騎乗数が少ないほど今年全体の3着内率に寄せる
const JOCKEY_PRIOR_RIDES = 20;
function jockeyYearRate(j: JockeyYear | undefined) {
  if (!j || j.n === 0) return { starts: 0, rate: 0 };
  return { starts: j.n, rate: (j.venueTop3 + JOCKEY_PRIOR_RIDES * (j.top3 / j.n)) / (j.venueN + JOCKEY_PRIOR_RIDES) };
}
const pct = (rate: number) => Math.round(rate * 100) + "%";
// 「N走・勝率 a%・連対率 b%・3着以内率 c%」（勝ち・連対の数がないときは3着以内率だけ）
function recordText(starts: number, top3: number, wins?: number, top2?: number) {
  if (!starts) return "0走";
  const parts = [`${starts}走`];
  if (wins != null) parts.push(`勝率 ${pct(wins / starts)}`);
  if (top2 != null) parts.push(`連対率 ${pct(top2 / starts)}`);
  parts.push(`3着以内率 ${pct(top3 / starts)}`);
  return parts.join("・");
}

function buildFactorScores(horses: Horse[]): Map<string, FactorScore[]> {
  const factors = [
    { label: "全体成績", get: (horse: Horse) => { const s = horse.performanceStats; return { starts: s?.parsedStarts ?? 0, rate: s?.parsedStarts ? s.top3 / s.parsedStarts : 0 }; } },
    { label: "重賞実績", get: (horse: Horse) => { const s = horse.performanceStats; return { starts: s?.gradedStarts ?? 0, rate: s?.gradedStarts ? (s.gradedTop3 ?? s.gradedWins) / s.gradedStarts : 0 }; } },
    { label: "競馬場・馬場適性", get: (horse: Horse) => { const s = horse.performanceStats; return { starts: s?.sameVenueSurfaceStarts ?? 0, rate: s?.sameVenueSurfaceStarts ? s.sameVenueSurfaceTop3 / s.sameVenueSurfaceStarts : 0 }; } },
    { label: "距離適性", get: (horse: Horse) => { const s = horse.performanceStats; return { starts: s?.similarDistanceStarts ?? 0, rate: s?.similarDistanceStarts ? s.similarDistanceTop3 / s.similarDistanceStarts : 0 }; } },
    { label: "馬場適性", get: (horse: Horse) => { const s = horse.performanceStats; return { starts: s?.sameGoingStarts ?? 0, rate: s?.sameGoingStarts ? s.sameGoingTop3 / s.sameGoingStarts : 0 }; } },
    { label: "枠順実績", get: (horse: Horse) => { const c = horse.courseFrame; return { starts: c?.starts ?? 0, rate: c?.starts ? c.top3 / c.starts : 0 }; } },
    { label: "調子", get: (horse: Horse) => ({ starts: horse.form?.runs.length ?? 0, rate: horse.form?.raw ?? 0 }) },
    { label: "種牡馬", get: (horse: Horse) => { const a = horse.pedigreeAptitude?.sources.find((x) => x.label === "父")?.aptitude; return { starts: a?.bandStarts ?? 0, rate: a?.bandStarts ? a.bandTop3 / a.bandStarts : 0 }; } },
    { label: "血統適性", get: (horse: Horse) => { const a = horse.pedigreeAptitude; return { starts: a?.conditionRate != null ? 1 : 0, rate: a?.conditionRate ?? 0 }; } },
    { label: "騎手(今年)", get: (horse: Horse) => jockeyYearRate(horse.prediction?.jockey) },
  ];
  const result = new Map<string, FactorScore[]>();
  for (const factor of factors) {
    const values = horses.map((horse) => ({
      horseId: horse.horseId,
      ...factor.get(horse),
    })).filter((item) => item.starts > 0);
    if (!values.length) continue;
    const mean = values.reduce((sum, item) => sum + item.rate, 0) / values.length;
    const variance = values.reduce((sum, item) => sum + Math.pow(item.rate - mean, 2), 0) / values.length;
    const sd = Math.sqrt(variance);
    const scored = values.map((item) => ({
      ...item,
      score: sd === 0 ? 50 : Math.max(20, Math.min(80, 50 + 10 * (item.rate - mean) / sd)),
    })).sort((a, b) => b.score - a.score);
    let currentRank = 0;
    let previousScore: number | null = null;
    scored.forEach((item, index) => {
      if (previousScore === null || Math.abs(previousScore - item.score) >= 0.05) currentRank = index + 1;
      previousScore = item.score;
      const list = result.get(item.horseId) ?? [];
      list.push({
        label: factor.label,
        score: Math.round(item.score * 10) / 10,
        starts: item.starts,
        rate: item.rate,
        rank: currentRank,
        rankedCount: scored.length,
      });
      result.set(item.horseId, list);
    });
  }
  return result;
}

const NO_DATA = "評価に必要なデータが未取得";
function buildCategoryRanks(
  horses: Horse[],
  factorScores: Map<string, FactorScore[]>,
  distanceMeters: number | null,
  venue: string | null,
  surface: string | null = null,
): Map<string, CategoryRank[]> {
  const result = new Map<string, CategoryRank[]>();
  const categories = ["全体成績", "重賞実績", "調子", "騎手", "調教", "血統", "距離適性", "コース適性", "馬場適性", "枠順", "種牡馬", "ポジション"];
  for (const horse of horses) {
    result.set(horse.horseId, categories.map((label) => ({
      label, rank: null, total: 0, detail: NO_DATA,
    })));
  }
  const distanceValues = horses.map((horse) => {
    const value = (factorScores.get(horse.horseId) ?? []).find((item) => item.label === "距離適性");
    return value ? { horseId: horse.horseId, score: value.score, starts: value.starts, rate: value.rate } : null;
  }).filter((value): value is { horseId: string; score: number; starts: number; rate: number } => value !== null)
    .sort((a, b) => b.score - a.score);
  let distanceRank = 0;
  let previousDistanceScore: number | null = null;
  distanceValues.forEach((value, index) => {
    if (previousDistanceScore === null || Math.abs(previousDistanceScore - value.score) >= 0.05) distanceRank = index + 1;
    previousDistanceScore = value.score;
    const row = result.get(value.horseId)?.find((item) => item.label === "距離適性");
    if (row) {
      row.rank = distanceRank;
      row.total = distanceValues.length;
      const st = horses.find((horse) => horse.horseId === value.horseId)?.performanceStats;
      row.detail = `今回の距離±200mの全過去走 ${recordText(value.starts, st?.similarDistanceTop3 ?? Math.round(value.rate * value.starts), st?.similarDistanceWins, st?.similarDistanceTop2)}`;
    }
  });
  const assignFactorRank = (factorLabel: string, categoryLabel: string, detailBuilder: (value: FactorScore, horseId: string) => string) => {
    const values = horses.map((horse) => {
      const factor = (factorScores.get(horse.horseId) ?? []).find((item) => item.label === factorLabel);
      return factor ? { horseId: horse.horseId, factor } : null;
    }).filter((value): value is { horseId: string; factor: FactorScore } => value !== null)
      .sort((a, b) => b.factor.score - a.factor.score);
    let rank = 0;
    let previousScore: number | null = null;
    values.forEach((value, index) => {
      if (previousScore === null || Math.abs(previousScore - value.factor.score) >= 0.05) rank = index + 1;
      previousScore = value.factor.score;
      const row = result.get(value.horseId)?.find((item) => item.label === categoryLabel);
      if (row) {
        row.rank = rank;
        row.total = values.length;
        row.detail = detailBuilder(value.factor, value.horseId);
      }
    });
  };
  const statsOf = (horseId: string) => horses.find((horse) => horse.horseId === horseId)?.performanceStats;
  assignFactorRank("競馬場・馬場適性", "コース適性", (value, horseId) => {
    const st = statsOf(horseId);
    return `同競馬場・同芝ダート ${recordText(value.starts, st?.sameVenueSurfaceTop3 ?? 0, st?.sameVenueSurfaceWins, st?.sameVenueSurfaceTop2)}`;
  });
  const goingUsed = horses.find((horse) => horse.performanceStats?.goingUsed)?.performanceStats?.goingUsed ?? null;
  assignFactorRank("馬場適性", "馬場適性", (value, horseId) => {
    const st = statsOf(horseId);
    return `${goingUsed ?? "同じ馬場"}での過去走 ${recordText(value.starts, st?.sameGoingTop3 ?? 0, st?.sameGoingWins, st?.sameGoingTop2)}`;
  });
  assignFactorRank("全体成績", "全体成績", (value, horseId) => {
    const st = statsOf(horseId);
    return `全過去走 ${recordText(value.starts, st?.top3 ?? 0, st?.wins, st?.top2)}`;
  });
  assignFactorRank("種牡馬", "種牡馬", () => "");
  assignFactorRank("重賞実績", "重賞実績", (value, horseId) => {
    const st = statsOf(horseId);
    return `重賞 ${recordText(value.starts, st?.gradedTop3 ?? 0, st?.gradedWins, st?.gradedTop2)}`;
  });
  assignFactorRank("騎手(今年)", "騎手", () => "");
  assignFactorRank("調子", "調子", () => "");
  assignFactorRank("血統適性", "血統", () => "");
  assignFactorRank("枠順実績", "枠順", (_value, horseId) => {
    const c = horses.find((horse) => horse.horseId === horseId)?.courseFrame;
    return c ? `${venue ?? ""}${distanceMeters ? distanceMeters + "m" : ""}のこの枠（${c.years[0]}〜${c.years[c.years.length - 1]}年）${c.starts}頭・3着以内率 ${pct(c.top3 / c.starts)}（コース全体 ${pct(c.courseTop3 / c.courseStarts)}）` : "";
  });


  const positionValues = horses.map((horse) => {
    const stats = horse.performanceStats;
    if (!stats || stats.positionStarts === 0) return null;
    return {
      horseId: horse.horseId,
      starts: stats.positionStarts,
      averageGain: stats.positionGainTotal / stats.positionStarts,
    };
  }).filter((value): value is { horseId: string; starts: number; averageGain: number } => value !== null)
    .sort((a, b) => b.averageGain - a.averageGain);
  let positionRank = 0;
  let previousPositionValue: number | null = null;
  positionValues.forEach((value, index) => {
    if (previousPositionValue === null || Math.abs(previousPositionValue - value.averageGain) >= 0.05) {
      positionRank = index + 1;
    }
    previousPositionValue = value.averageGain;
    const row = result.get(value.horseId)?.find((item) => item.label === "ポジション");
    if (row) {
      row.rank = positionRank;
      row.total = positionValues.length;
      const direction = value.averageGain >= 0 ? "平均順位上昇" : "平均順位後退";
      row.detail = `4角からゴールまで ${direction} ${Math.abs(value.averageGain).toFixed(1)}位（${value.starts}走）`;
    }
  });

  for (const horse of horses) {
    const rows = result.get(horse.horseId) ?? [];
    const row = (label: string) => rows.find((item) => item.label === label);
    const apt = horse.pedigreeAptitude;
    const bloodlineRow = row("血統");
    if (bloodlineRow && apt) {
      // 2026-12-08（依頼者「もっとシンプルに」）：結論だけ。元は父・母父・母母父の産駒成績（50:25:12.5）
      // 2026-12-18（依頼者）：言葉でなく S〜D。距離は今回の距離区分の評価（app/lib/pedigreeText.ts の bloodlineGradeTexts）
      // 2026-12-18（依頼者）：下の「（父…の産駒成績から）」は出さない
      bloodlineRow.detail = bloodlineGradeTexts(apt, surface, pedigreeGrade.cuts as BloodGradeCuts).join(" / ");
    }
    const sireRow = row("種牡馬");
    const sire = apt?.sources.find((s) => s.label === "父");
    if (sireRow) {
      if (sire) {
        const a = sire.aptitude;
        sireRow.detail = [
          `父：${sire.name ?? horse.pedigree?.sire ?? ""}${horse.pedigree?.sireLine ? `（${horse.pedigree.sireLine}）` : ""}`,
          a.band && a.bandStarts ? `産駒の今回距離帯 ${a.bandStarts}走・3着内率 ${pct(a.bandTop3 / a.bandStarts)}` : null,
          Object.keys(a.bandRates).length ? `距離別3着内率：${bandText(a.bandRates)}` : null,
          a.heavyRatio != null ? `道悪：${a.heavyRatio >= 1.1 ? "得意" : a.heavyRatio <= 0.9 ? "苦手" : "普通"}（良の${a.heavyRatio.toFixed(2)}倍）` : null,
        ].filter(Boolean).join(" / ");
      } else if (horse.pedigree?.sire) {
        sireRow.detail = `父：${horse.pedigree.sire}（産駒成績を取得できず）`;
      }
    }
    const jockeyRow = row("騎手");
    const j = horse.prediction?.jockey;
    if (jockeyRow && j) {
      jockeyRow.detail = j.n === 0
        ? `今年の騎乗データなし（${horse.raceEntry?.jockey ?? ""}）`
        : `今年：全体 ${j.n}騎乗・3着内率 ${pct(j.top3 / j.n)}` +
          ` / ${venue ?? "同競馬場"} ${j.venueN}騎乗${j.venueN ? "・" + pct(j.venueTop3 / j.venueN) : ""}` +
          ` / 同コース ${j.courseN}騎乗${j.courseN ? "・" + pct(j.courseTop3 / j.courseN) : ""}`;
    }
    const formRow = row("調子");
    const form = horse.form;
    if (formRow && form) {
      formRow.detail = form.runs.length === 0 ? "近走データなし" :
        `調子偏差値 ${form.deviation != null ? form.deviation.toFixed(1) : "-"}（近${form.runs.length}走: ` +
        form.runs.map((r) => `${r.finish ?? "中止"}着${r.field ? "/" + r.field + "頭" : ""}${r.timeDiff != null ? " " + r.timeDiff.toFixed(1) + "秒差" : ""}${r.agari != null ? " 上がり" + r.agari.toFixed(1) : ""}`).join("、") + "）";
    }
  }

  return result;
}

// AI予測の補足情報を「項目名・内容」の行にする
const FRAME_COLORS: Record<number, [string, string]> = {
  1: ["#f4f4f4", "#111"], 2: ["#222", "#fff"], 3: ["#d8323a", "#fff"], 4: ["#2a6ad8", "#fff"],
  5: ["#f2cf2a", "#111"], 6: ["#2e9e4f", "#fff"], 7: ["#f08a24", "#111"], 8: ["#f39ac0", "#111"],
};
function HorseNumberBadge({ entry }: { entry: Entry | null }) {
  // 枠順の確定前（ジャパンカップなどは木曜）は馬番がない。列の並びが崩れないように、空の札を出す
  if (entry?.horseNumber == null) return <span className="horse-number-badge pending" title="枠順の確定前">-</span>;
  const colors = entry.frameNumber != null ? FRAME_COLORS[entry.frameNumber] : undefined;
  return <span className="horse-number-badge" title={entry.frameNumber != null ? entry.frameNumber + "枠" : undefined}
    style={colors ? { background: colors[0], color: colors[1] } : undefined}>{entry.horseNumber}</span>;
}

const BAND_NAMES: Record<string, string> = { "-1400": "〜1400m", "-1800": "〜1800m", "-2200": "〜2200m", "-2600": "〜2600m", "2600-": "2600m〜" };
const bandText = (rates: Record<string, number>) =>
  Object.entries(rates).map(([band, rate]) => `${BAND_NAMES[band] ?? band} ${Math.round(rate * 100)}%`).join("・");

// 人気の急な変化（2026-12-01）：文字は足さず、馬の行の枠の色で出す（急上昇＝赤・急降下＝青。依頼者の指示）
const moveClass = (move: OddsMove | undefined) => move ? " odds-move-" + move.kind : "";
const moveTitle = (move: OddsMove | undefined) => move ? (move.kind === "up" ? "人気急上昇" : "人気急降下") : undefined;
function OddsMoveLegend({ moves }: { moves: Record<string, OddsMove> }) {
  const kinds = new Set(Object.values(moves).map((m) => m.kind));
  if (!kinds.size) return null;
  return <p className="odds-move-legend">
    {kinds.has("up") && <span className="up">赤い枠＝人気急上昇</span>}
    {kinds.has("down") && <span className="down">青い枠＝人気急降下</span>}
  </p>;
}

function HorseDetailCard({ horse, mark, onMarkChange, odds, prevOdds, raceDate, move }: {
  horse: Horse; mark: string; onMarkChange: (horseId: string, mark: string) => void; odds: HorseOdds | null; prevOdds?: HorseOdds | null; raceDate: string | null; move?: OddsMove;
}) {
  const [expanded, setExpanded] = useState(false);
  const [showMore, setShowMore] = useState(false);
  const entry = horse.raceEntry;
  const profile = horse.profile ?? [];
  const profileValue = (label: string) => profile.find((item) => item.label.includes(label))?.value;
  const histories = horse.performances ?? [];
  const pedigree = horse.pedigree;
  const sire = pedigree?.sire ?? profileValue("父") ?? "";
  const damsire = pedigree?.damsire ?? "";
  const facts: [string, string][] = ([
    ["馬体重", entry?.bodyWeight == null ? "" : String(entry.bodyWeight) + "kg"],
    ["人気", odds?.popularity != null ? String(odds.popularity) + "番人気" : entry?.popularity == null ? "" : String(entry.popularity) + "番人気"],
    ["単勝", odds?.win ? odds.win.toFixed(1) + "倍" : ""],
    ["複勝", odds?.place ? odds.place.min.toFixed(1) + (odds.place.max ? "〜" + odds.place.max.toFixed(1) : "") + "倍" : ""],
    ["調教師", entry?.trainer ?? ""],
    ["獲得賞金", profileValue("中央獲得賞金") ?? ""],
    ["主な勝ち鞍", profileValue("主な勝ち鞍") ?? ""],
    ["父系統", pedigree?.sireLine ?? ""],
    ["母", pedigree?.dam ?? ""],
    ["クロス", (pedigree?.crosses ?? []).map((cross) =>
      `${cross.name} ${cross.generations}${cross.percentage === null ? "" : `（${cross.percentage}%）`}`).join("、")],
  ] as [string, string][]).filter(([, value]) => value !== "" && value !== "-");
  const pedigreeRows = (pedigree?.ancestors ?? []).filter((ancestor) => ancestor.generation <= 3);
  const recent = histories.slice(0, 5);
  const v = (run: { values: Record<string, string> }, key: string) => run.values[key] ?? "";
  return <details className={"horse-detail" + moveClass(move)} title={moveTitle(move)} onToggle={(event) => setExpanded(event.currentTarget.open)}>
    <summary className="horse-summary entry-row">
      <HorseNumberBadge entry={entry} />
      <span className="horse-main">
        <b>{horse.name}</b>
        <small>{[entry?.sexAge, entry?.jockey, entry?.carriedWeight != null ? String(entry.carriedWeight) : null].filter(Boolean).join("・")}</small>
      </span>
      <span className="entry-body-weight">{displayBodyWeight(horse, raceDate) != null ? <><b>{displayBodyWeight(horse, raceDate)}kg</b><small>馬体重</small></> : ""}</span>
      <span className="ai-odds">{odds?.win ? <><b className={odds.popularity != null && odds.popularity <= 3 ? "fav" : ""}>{odds.win.toFixed(1)}</b><small>{odds.popularity}番人気</small><PrevOdds now={odds} prev={prevOdds} /></> : <small>-</small>}</span>
      {/* 印の操作で開閉しないように、クリックの既定動作（summary の開閉）を止める */}
      <span className="horse-mark-slot" onClick={(event) => event.preventDefault()}>
        <select className={"horse-mark-select" + (mark ? " marked" : "")} aria-label={horse.name + "の印"} value={mark}
          onChange={(event) => onMarkChange(horse.horseId, event.target.value)}>
          {MARK_OPTIONS.map((option) => <option key={option || "none"} value={option}>{option || "印"}</option>)}
        </select>
      </span>
    </summary>
    {expanded && <div className="horse-body entry-body">
      {recent.length > 0 && <div className="entry-runs">
        <h4>近5走</h4>
        {recent.map((run, index) => {
          const finish = Number(v(run, "着順"));
          return <div className="entry-run" key={index}>
            <span className="entry-run-date">{v(run, "日付").slice(2)}</span>
            <span className="entry-run-race">{v(run, "レース名")}<small>{[v(run, "距離"), v(run, "馬場"), v(run, "騎手")].filter(Boolean).join(" ")}</small>
              {(v(run, "タイム") || v(run, "上り")) && <small>{[v(run, "タイム") ? "タイム " + v(run, "タイム") : null, v(run, "上り") ? "上がり3F " + v(run, "上り") : null].filter(Boolean).join("・")}</small>}</span>
            <span className={"entry-run-finish" + (finish >= 1 && finish <= 3 ? " place-" + finish : "")}><b>{v(run, "着順")}</b><small>/{v(run, "頭数")}着</small>
              {v(run, "着差") && finish !== 1 && <small>{v(run, "着差")}秒差</small>}</span>
          </div>;
        })}
      </div>}
      {lapTimeText(horse.prediction) && <p className="entry-sub">{lapTimeText(horse.prediction)}</p>}
      {(horse.jraLaps?.length ?? 0) > 0 && <JraLapBlock runs={horse.jraLaps!} />}
      <p className="entry-blood">父 <b>{sire || "-"}</b>　母 {pedigree?.dam ?? "-"}　母父 {damsire || "-"}</p>
      <p className="entry-sub">{[entry?.bodyWeight != null ? "馬体重 " + entry.bodyWeight + "kg" : null, entry?.trainer ? "調教師 " + entry.trainer : null,
        odds?.place ? "複勝 " + odds.place.min.toFixed(1) + (odds.place.max ? "〜" + odds.place.max.toFixed(1) : "") + "倍" : null].filter(Boolean).join("　")}</p>
      <button type="button" className="more-button" onClick={() => setShowMore((x) => !x)}>{showMore ? "閉じる" : "もっと見る（全戦績・血統表など）"}</button>
      {showMore && <>
        {facts.length > 0 && <dl className="fact-list">
          {facts.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
        </dl>}
        {histories.length > 0 && <div className="detail-block">
          <h4>戦績（{histories.length}走）</h4>
          <div className="history-table-wrap">
            <table className="history-table run-table">
              <thead><tr><th>日付</th><th>レース</th><th>着順</th><th>人気</th><th>距離</th><th>馬場</th><th>タイム</th><th>着差</th><th>通過</th><th>上り</th><th>騎手</th><th>斤量</th><th>馬体重</th></tr></thead>
              <tbody>{histories.map((run, index) => {
                const finish = Number(v(run, "着順"));
                return <tr key={index}>
                  <td>{v(run, "日付").slice(2)}</td>
                  <td className="run-race"><span>{v(run, "開催")}</span>{v(run, "レース名")}</td>
                  <td className={"run-finish" + (finish >= 1 && finish <= 3 ? " place-" + finish : "")}>{v(run, "着順")}<small>/{v(run, "頭数")}</small></td>
                  <td>{v(run, "人気")}</td><td>{v(run, "距離")}</td><td>{v(run, "馬場")}</td><td>{v(run, "タイム")}</td>
                  <td>{v(run, "着差")}</td><td>{v(run, "通過")}</td><td>{v(run, "上り")}</td><td>{v(run, "騎手")}</td>
                  <td>{v(run, "斤量")}</td><td>{v(run, "馬体重")}</td>
                </tr>;
              })}</tbody>
            </table>
          </div>
        </div>}
        {pedigreeRows.length > 0 && <div className="detail-block">
          <h4>血統（3代）</h4>
          <div className="history-table-wrap">
            <table className="pedigree-table">
              <tbody>{pedigreeRows.filter((ancestor) => ancestor.generation === 3).map((ancestor) => {
                const parent = pedigreeRows.find((item) => item.position === ancestor.position.slice(0, 2));
                const grand = pedigreeRows.find((item) => item.position === ancestor.position.slice(0, 1));
                const first = ancestor.position.endsWith("F");
                const side = ancestor.position.startsWith("F") ? "sire-side" : "dam-side";
                return <tr key={ancestor.position} className={side}>
                  {ancestor.position.slice(1) === "FF" && grand && <td rowSpan={4} className="ped-1"><b>{grand.name}</b></td>}
                  {first && parent && <td rowSpan={2} className="ped-2">{parent.name}</td>}
                  <td className="ped-3">{ancestor.name}{ancestor.country ? `（${ancestor.country}）` : ""}</td>
                </tr>;
              })}</tbody>
            </table>
          </div>
        </div>}
      </>}
    </div>}
  </details>;
}

// 出走馬の中で上位3位以内 → 強み、下位3位以内 → 弱み
function strengthsOf(categories: CategoryRank[]) {
  const ranked = categories.filter((c) => c.rank !== null && c.total >= 4);
  return {
    strong: ranked.filter((c) => c.rank! <= 3).map((c) => c.label),
    weak: ranked.filter((c) => c.rank! > 3 && c.rank! > c.total - 3).map((c) => c.label),
  };
}

/** AIスコアのもとの確率：勝率（2026-11-29、依頼者の判断。それまでは3着以内確率）。勝率がないとき（勝率モデルなし）は3着以内確率 */
const scoreProb = (p: Prediction) => p.winProbability ?? p.probability;

/** AIスコア＝勝率の、出走馬の中での偏差値（平均50・標準偏差10）。全馬同じ確率なら50 */
function scoreDeviations(horses: Horse[]): Map<string, number> {
  const rows = horses.filter((h) => h.prediction);
  const ps = rows.map((h) => scoreProb(h.prediction!));
  const mean = ps.reduce((s, x) => s + x, 0) / (ps.length || 1);
  const sd = Math.sqrt(ps.reduce((s, x) => s + (x - mean) * (x - mean), 0) / (ps.length || 1));
  return new Map(rows.map((h, i) => [h.horseId, sd > 0 ? 50 + 10 * (ps[i] - mean) / sd : 50]));
}

/** AIスコアの順位（勝率の高い順。1から） */
function scoreRanks(horses: Horse[]): Map<string, number> {
  const rows = horses.filter((h) => h.prediction).sort((a, b) => scoreProb(b.prediction!) - scoreProb(a.prediction!));
  return new Map(rows.map((h, i) => [h.horseId, i + 1]));
}

/** 偏差値をバーの長さ（%）に：20→0%、80→100%（平均50は真ん中） */
const scoreBar = (score: number) => Math.max(0, Math.min(100, (score - 20) / 60 * 100));


/** 観点の順位（2026-12-03、依頼者の指示：点は出さず、出走馬の中で何位かだけ） */
function RankText({ c, label }: { c: CategoryRank; label: string }) {
  return <span className="rank-only" role="img" aria-label={c.rank != null ? `${label} ${c.rank}位（${c.total}頭中）` : `${label} 順位なし`}>
    {c.rank != null ? <><b>{c.rank}</b><small>位/{c.total}頭</small></> : <small>-</small>}
  </span>;
}

function probabilityTier(rank: number | undefined) {
  if (rank === undefined) return "";
  return rank <= 3 ? " tier-top" : rank <= 6 ? " tier-mid" : "";
}

function OverallHorseCard({ horse, categories, mark, onMarkChange, odds, prevOdds, score, scoreRank, onOpen, shapState, move, showTop3 }: {
  horse: Horse; total: number; showTop3?: boolean; categories: CategoryRank[]; mark: string; onMarkChange: (horseId: string, mark: string) => void;
  odds: HorseOdds | null; prevOdds?: HorseOdds | null; score: number | null; scoreRank: number | undefined;
  onOpen: () => void; shapState: ShapState; move?: OddsMove;
}) {
  const prediction = horse.prediction;
  const probability = prediction ? scoreProb(prediction) * 100 : null; // 行と札に出す確率は勝率（AIスコアのもと）
  // 3着内率順のときは、行の小さい確率を3着内率にする
  const rowProb = showTop3 ? (prediction ? prediction.probability * 100 : null) : probability;
  const probabilityText = probability === null ? "算出不可" : probability.toFixed(1) + "%";
  const top3Text = prediction ? (prediction.probability * 100).toFixed(1) + "%" : "算出不可";
  const entry = horse.raceEntry;
  const { strong, weak } = strengthsOf(categories);
  const heavy = prediction?.heavyNote && (prediction.heavyNote.applied || prediction.heavyNote.show) ? prediction.heavyNote : null;

  return <details className={"prediction-horse-details" + probabilityTier(scoreRank) + moveClass(move)} title={moveTitle(move)} onToggle={(event) => { if (event.currentTarget.open) onOpen(); }}>
    <summary className="prediction-horse-summary ai-row">
      <HorseNumberBadge entry={entry} />
      <span className="horse-main">
        <b>{horse.name}</b>
        <small>{entry?.jockey ?? ""}</small>
        {prediction?.foreign && <small><span className="foreign-tag">外国馬</span></small>}
      </span>
      <span className="ai-odds">
        {odds?.win != null ? <><b className={odds.popularity != null && odds.popularity <= 3 ? "fav" : ""}>{odds.win.toFixed(1)}</b><small>{odds.popularity}番人気</small><PrevOdds now={odds} prev={prevOdds} /></> : <small>-</small>}
      </span>
      <span className="ai-score" role="img" aria-label={horse.name + " AIスコア（出走馬の中の偏差値） " + (score === null ? "算出不可" : score.toFixed(1)) + "、勝率 " + probabilityText + (showTop3 ? "、3着以内 " + top3Text : "")}>
        <span className="ai-score-num"><strong>{score === null ? "-" : Math.round(score)}</strong>
          <small>{rowProb === null ? "-" : (rowProb < 10 ? rowProb.toFixed(1) : Math.round(rowProb)) + "%"}</small></span>
        <span className="ai-score-track">
          <span className="ai-score-fill" style={{ width: (score === null ? 0 : scoreBar(score)) + "%" }} />
          <span className="ai-score-avg" style={{ left: scoreBar(50) + "%" }} />
        </span>
      </span>
      {/* 自分の印（出馬表と同じもの。2026-12-10 依頼者「予想結果タブでも印を打てるように」）。操作で行が開かないように止める */}
      <span className="horse-mark-slot" onClick={(event) => event.preventDefault()}>
        <select className={"horse-mark-select" + (mark ? " marked" : "")} aria-label={horse.name + "の印"} value={mark}
          onChange={(event) => onMarkChange(horse.horseId, event.target.value)}>
          {MARK_OPTIONS.map((option) => <option key={option || "none"} value={option}>{option || "印"}</option>)}
        </select>
      </span>
    </summary>

    <div className="horse-result-content ai-detail">
      <div className="ai-detail-head">
        <div>
          <b>{horse.name}</b>
          <small>{[odds?.win != null ? odds.win.toFixed(1) + "倍 " + (odds.popularity ?? "-") + "番人気" : null, entry?.sexAge, entry?.jockey,
            entry?.carriedWeight != null ? entry.carriedWeight.toFixed(1) + "kg" : null].filter(Boolean).join(" / ")}</small>
          {prediction && prediction.winProbability != null && prediction.top2Probability != null &&
            <small>勝率 {(prediction.winProbability * 100).toFixed(1)}% ・ 連対率 {(prediction.top2Probability * 100).toFixed(1)}% ・ 3着以内 {top3Text}</small>}
        </div>
        <span className="ai-detail-score"><small>AIスコア</small><strong>{score === null ? "-" : Math.round(score)}</strong><small>勝率 {probability === null ? "-" : probability.toFixed(1) + "%"}</small></span>
      </div>
      {(prediction?.narRuns ?? 0) > 0 && <p className="nar-note">地方交流重賞{prediction!.narRuns}走を過去走に追加（効き方は未検証）</p>}
      {/* 観点ごとの順位。行を開いたときに /api/shap で計算して出す */}
      {!horse.prediction?.shapGroups && <ShapStatus state={shapState} onRetry={onOpen} />}
      {categories.length > 0 && <section className="ai-breakdown">
        <h4>観点別の順位</h4><p>その観点が AIスコアを押し上げた量の、出走馬の中での順位</p>
        <ul className="factor-list ai-ranks">
          {categories.map((c) => <li key={c.label}>
            <details className={c.rank !== null && c.rank <= 3 && c.total >= 4 ? "top" : ""}>
              <summary>
                <span className="rank-label">{c.label}{c.type && <small>{c.type}</small>}</span>
                <RankText c={c} label={c.label} />
              </summary>
              {(!c.sub || c.sub.length <= 1) && c.detail && <p>{c.detail}</p>}
              <SubGroupList c={c} />
            </details>
          </li>)}
        </ul>
      </section>}
      {strong.length > 0 && <section className="ai-points plus">
        <h4>プラス評価ポイント</h4><p>出走馬の中で上位3頭に入る観点</p>
        <BigGroupChips labels={strong} categories={categories} />
      </section>}
      {weak.length > 0 && <section className="ai-points minus">
        <h4>マイナス評価ポイント</h4><p>出走馬の中で下位3頭に入る観点</p>
        <BigGroupChips labels={weak} categories={categories} />
      </section>}
      {heavy && <p className="heavy-note" role="note">
        ⚠ 道悪（重・不良）未経験・血統は道悪{heavy.label}（血統の道悪倍率 {heavy.ratio.toFixed(2)}倍）。血統の道悪適性は、AIスコアにすでに含めて計算している。
      </p>}
    </div>
  </details>;
}

/** まとまりの中身：細かい観点ごとの点・順位と、押すとその中の主な項目 */
function SubGroupList({ c }: { c: CategoryRank }) {
  if (!c.sub?.length || c.sub.length === 1) return null; // 中身が1つ（血統・騎手）は、まとまりの説明に中身を出す
  return <ul className="factor-list ai-ranks sub-groups">
    {c.sub.map((s) => <li key={s.label}>
      <details className={s.rank !== null && s.rank <= 3 && s.total >= 4 ? "top" : ""}>
        <summary>
          <span className="rank-label">{s.label}{s.type && <small>{s.type}</small>}</span>
          <RankText c={s} label={s.label} />
        </summary>
        {s.detail && <p>{s.detail}</p>}
      </details>
    </li>)}
  </ul>;
}

/** プラス・マイナス評価ポイントの札。押すと中の細かい観点が出る */
function BigGroupChips({ labels, categories }: { labels: string[]; categories: CategoryRank[] }) {
  return <div className="big-chips">{labels.map((label) => {
    const c = categories.find((x) => x.label === label);
    return <details key={label}>
      <summary><span>{label}{c?.rank != null ? `（${c.rank}位/${c.total}頭）` : ""}</span></summary>
      {c && c.sub?.length === 1 && <p>{c.detail}</p>}
      {c && <SubGroupList c={c} />}
    </details>;
  })}</div>;
}

// AIスコアの内訳（SHAP）は、内訳を開いたとき（馬の行を開く・観点別）に /api/shap で計算する（2026-11-25。レースを開くのを速くするため）
type ShapState = "idle" | "loading" | "done" | "error";
type ShapGroupsData = NonNullable<Prediction["shapGroups"]>;

function ShapStatus({ state, onRetry }: { state: ShapState; onRetry: () => void }) {
  if (state === "error") return <p className="missing-note">評価ポイントを計算できなかった。<button type="button" className="refresh-button" onClick={onRetry}>もう一度</button></p>;
  return <p className="missing-note"><span className="loading-spinner" aria-hidden="true" /> 評価ポイントを計算中…（出走馬全部を比べるので、最初の1回だけ1秒ほどかかる）</p>;
}

/** 観点別：観点を選ぶと、全馬をその観点の偏差値のバーで並べる（偏差値の高い順）。脚質は型の名前も出す. */
function FactorView({ horses, categoryRanks, factor, onFactor, shapState, onRetry }: {
  horses: Horse[]; categoryRanks: Map<string, CategoryRank[]>; factor: string; onFactor: (f: string) => void;
  shapState: ShapState; onRetry: () => void;
}) {
  if (shapState !== "done") return <section className="factor-view"><ShapStatus state={shapState} onRetry={onRetry} /></section>;
  const groups = BIG_GROUPS.filter((g) => horses.some((h) => categoryRanks.get(h.horseId)?.some((c) => c.label === g)));
  const rows = horses.map((h) => ({ h, c: categoryRanks.get(h.horseId)?.find((c) => c.label === factor) }))
    .filter((x): x is { h: Horse; c: CategoryRank } => !!x.c && x.c.points != null)
    .sort((a, b) => b.c.points! - a.c.points!);
  return <section className="factor-view">
    <div className="factor-chips" role="group" aria-label="観点">
      {groups.map((g) => <button key={g} type="button" className={g === factor ? "active" : ""} onClick={() => onFactor(g)}>{g}</button>)}
    </div>
    <ul className="factor-list ai-ranks">
      {rows.map(({ h, c }) => <li key={h.horseId}>
        <details className={c.rank !== null && c.rank <= 3 && c.total >= 4 ? "top" : ""}>
          <summary>
            <span className="factor-horse"><HorseNumberBadge entry={h.raceEntry} /><span className="rank-label">{h.name}
              {c.type && <small>{c.type}</small>}</span></span>
            <RankText c={c} label={`${h.name} ${factor}`} />
          </summary>
          {c.detail && <p>{c.detail}</p>}
          <SubGroupList c={c} />
        </details>
      </li>)}
    </ul>
    <p className="ai-ranks-note">数字＝その観点が AIスコアを押し上げた量の、出走馬の中での順位。順位の高い順。押すと中の細かい観点、さらに押すと主な項目が出る。</p>
  </section>;
}

// ===== 買い目（AIの確率から自動で組む。予算 1000円。計算は app/lib/bets.ts） =====
const ODDS_FIELD: Record<BetType, keyof OddsData> = { 単勝: "win", 複勝: "place", ワイド: "wide", 馬連: "umaren", "3連複": "trio" };
const BET_TYPES: BetType[] = ["単勝", "複勝", "ワイド", "馬連", "3連複"];


const MARK_MEANING: Record<AiMark, string> = {
  "◎": "本命", "○": "対抗", "▲": "単穴", "☆": "穴", "△": "連下", "消": "消し",
};
// 印の説明（2026-12-06 から。app/lib/marks.ts）
const MARK_LEGEND = "◎本命（AIの勝率1位）・○対抗（勝率2位）・▲単穴（勝率3位）・☆人気薄の狙い目・△連下（AIの3着以内確率の上位）・消（人気だが割高）。"
  + "◎○▲△はAIだけの意見で、オッズは見ていない（☆・消・「割高」だけオッズと比べる）。"
  + "◎○▲が割高（オッズの割に来にくい）なら「割高」と添える。△の中で3着以内確率が一番高い馬が「推奨」（5〜9番人気なら「推奨・中穴」）。☆△消は複数頭に付くことがある。";

function MarksPanel({ horses, inTraining, odds, values, longshot, horseOdds, winCoef, evidence, betsEvidence, raceClass, skipClasses, extras, graded, highProbEvidence }: {
  horses: Horse[]; inTraining: boolean; odds: OddsData | null; values: Map<number, ValueResult> | null;
  longshot: Map<number, number> | null;
  horseOdds: Map<string, HorseOdds>; winCoef: { ai: number; market: number } | null;
  evidence: MarksEvidence | null;
  betsEvidence: BetsEvidence | null;
  raceClass: string | null; skipClasses: string[]; // 案3：買い目の見送りを勧めるクラス（backtest_bets2.py）
  extras: Record<string, Record<string, { points: number; hit_rate: number; roi: number }>> | null; // 案5の過去の成績
  graded: boolean; // 重賞（G1・G2・G3）。「確率が高い」で該当なしの券種も、確率順の一番上の1点を出す（2026-12-05）
  highProbEvidence: { year: string; types: Record<string, { hit: number; roi: number }> } | null; // 「確率が高い」の過去成績（high_prob_bets.json の 2023年）
}) {
  // 印と買い目は app/lib/raceBets.ts（毎日の買い方の成績 scripts/ml/day_bets.ts と同じ計算）
  const planHorses = useMemo(() => horses.filter((h) => h.prediction?.probability != null && h.raceEntry?.horseNumber != null)
    .map((h) => ({ id: h.horseId, num: h.raceEntry!.horseNumber!, top3: h.prediction!.probability, baseWin: h.prediction!.baseWinProbability ?? null })), [horses]);
  const marks = useMemo(() => planMarks(planHorses, odds, values, longshot, horseOdds, winCoef), [planHorses, values, longshot, horseOdds, odds, winCoef]);
  const years = evidence ? Object.keys(evidence).sort() : [];
  const avg = (m: string, key: keyof MarkStats) => {
    const xs = years.map((y) => evidence![y].marks[m]?.[key]).filter((x): x is number => typeof x === "number");
    return xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : null;
  };
  const pct = (x: number | null) => (x == null ? "-" : Math.round(x * 100) + "%");
  // 推奨の△と推奨以外の△の3着内率（年をまとめて、頭数で重み付け）
  const pooled = (k: "recommend" | "triangleOther") => {
    const xs = years.map((y) => evidence![y][k]).filter((x): x is MarkStats => !!x && x.n > 0 && x.top3_rate != null);
    const n = xs.reduce((a, x) => a + x.n, 0);
    return n ? xs.reduce((a, x) => a + x.n * x.top3_rate!, 0) / n : null;
  };
  const recEvidence = evidence ? { rec: pooled("recommend"), other: pooled("triangleOther") } : null;
  // 同じ印の中では推奨を先頭に、あとは馬番の順
  const marked = AI_MARK_ORDER.flatMap((m) => horses.filter((h) => marks.get(h.horseId)?.mark === m)
    .sort((a, b) => Number(!!marks.get(b.horseId)?.recommend) - Number(!!marks.get(a.horseId)?.recommend)));
  const betPlans = useMemo(() => planBets(planHorses, marks, horseOdds, odds, values), [planHorses, marks, horseOdds, odds, values]);
  const [betMode, setBetMode] = useState<"prob" | "ev" | "high">("high");
  const betOdds = (t: MarkBetType, key: string): string | null => {
    const o = comboOdds(odds, t, key);
    return o ? o.min.toFixed(1) + (o.max ? "〜" + o.max.toFixed(1) : "") + "倍" : null;
  };
  // 券種ごとの買い目。確率順＝当たる確率の高い順、期待値順＝確率×オッズ（ワイドは下限）の高い順
  const betListsNow = useMemo(() => betLists(betPlans, odds, betMode, { graded }), [betPlans, betMode, odds, graded]);
  const betYears = betsEvidence ? Object.keys(betsEvidence).sort() : [];
  const betAvg = (t: MarkBetType, k: "hit_rate" | "roi" | "points_per_race") => {
    const xs = betYears.map((y) => betsEvidence![y][t]?.[k]).filter((x): x is number => typeof x === "number");
    return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
  };
  const scores = useMemo(() => scoreDeviations(horses), [horses]);
  // 案5：☆の馬のワイド ◎-☆・○-☆、3連複 ◎○-☆
  const stars = useMemo(() => starTickets(planHorses, marks, horseOdds, odds), [planHorses, marks, horseOdds, odds]);
  const extraAvg = (kind: string) => {
    const xs = extras ? Object.values(extras).map((y) => y[kind]).filter(Boolean) : [];
    if (!xs.length) return null;
    const hit = xs.reduce((a, x) => a + x.hit_rate, 0) / xs.length, roi = xs.reduce((a, x) => a + x.roi, 0) / xs.length;
    return `${Math.round(hit * 100)}%・回収率 ${Math.round(roi * 100)}%`;
  };

  return <section className="bets-panel">
    {inTraining && <p className="heavy-note" role="note">⚠ このレースの結果はAIの学習データに入っている。印は参考として見ること。</p>}
    {!marks.size ? <p className="state-panel">AIの勝率が出ていないため、印を付けられない。</p> : <>
      {!odds && <p className="bet-note">オッズを取得すると、☆（穴）・消と「割高」の判定が加わる。</p>}
      <ul className="ai-mark-list">
        {marked.map((h) => {
          const r = marks.get(h.horseId)!;
          const o = horseOdds.get(h.horseId);
          return <li key={h.horseId} className={"mark-" + MARK_MEANING[r.mark]}>
            <span className="ai-mark">{r.mark}{o?.popularity != null && <small className="ai-mark-pop">{o.popularity}番人気</small>}</span>
            <HorseNumberBadge entry={h.raceEntry} />
            <span className="ai-mark-name"><b>{h.name}</b>
              <small>{r.expensive && <i className="mark-chip chip-ex">割高</i>}{r.recommend && <i className={"mark-chip chip-rec" + (r.recommend === "推奨・中穴" ? " chip-mid" : "")}>{r.recommend}</i>}{r.reason}</small></span>
            <span className="ai-odds">{o?.win != null ? <><b>{o.win.toFixed(1)}</b><small>倍</small></> : <small>-</small>}</span>
            <span className="ai-mark-score"><b>{Math.round(scores.get(h.horseId) ?? 50)}</b><small>AIスコア</small></span>
          </li>;
        })}
      </ul>
      {betListsNow.length > 0 && <div className="mark-bets">
        <h3>印から作る買い目</h3>
        {/* 案3：AI が弱いクラス（新馬）は見送りを勧める */}
        {raceClass && skipClasses.includes(raceClass) && <p className="bet-skip">見送り推奨：{raceClass}のレースは、過去の買い目の回収率が全体より低い（AI が弱い）</p>}
        <div className="sort-toggle mark-bet-mode" role="group" aria-label="買い目の選び方">
          <button type="button" className={betMode === "high" ? "active" : ""} onClick={() => setBetMode("high")}>確率が高い</button>
          <button type="button" className={betMode === "prob" ? "active" : ""} onClick={() => setBetMode("prob")}>確率順</button>
          <button type="button" className={betMode === "ev" ? "active" : ""} onClick={() => setBetMode("ev")} disabled={!odds}>期待値順</button>
        </div>
        <p className="bet-note">印の付いた馬（消を除く）の組み合わせから、{betMode === "high" ? `券種ごとに、当たる確率が次の値以上の組だけ（ワイド40%・馬連15%・馬単8.5%・3連複10%・3連単5%。点数はレース次第で、ない券種は該当なし${graded ? "。重賞なので、該当なしの券種は確率順の一番上の1点を「基準未満」として出す" : ""}）` : betMode === "prob" ? "当たる確率の高い順" : "期待値（当たる確率×オッズ。ワイドは下限のオッズ）の高い順。確率がとても低い組は除く（確率順の最後の買い目の 1/3 未満）"}。1点100円。
          {betPlans.usedCombined ? "確率は AI と市場を合わせた3着以内確率から計算。" : <b className="bet-warn">オッズがないので、AI の3着以内確率だけで計算。</b>}
          {betPlans.pooled.length > 0 && `${betPlans.pooled.join("・")}は、その券種のオッズから計算。`}</p>
        {betListsNow.map((plan) => <details key={plan.type} className="mark-bet-card">
          <summary><b>{plan.type}</b><span>{plan.tickets.length}点</span><span className="mark-bet-hit">どれか当たる確率 <b>{plan.tickets.length ? pct(plan.hitProb) : "-"}</b></span></summary>
          {plan.tickets.length === 0 ? <p className="bet-note">{betMode === "high" ? `該当なし（確率が${Math.round(HIGH_PROB[plan.type].min * 1000) / 10}%以上の組がない）。` : plan.type === "馬単" ? "馬単はオッズを取っていないので、期待値の順は出せない。" : "オッズのある買い目がない。"}</p> :
          <ul>{plan.tickets.map((tk) => <li key={tk.key + tk.nums.join(">")}>
            <span className="mark-bet-combo">{tk.nums.map((n, i) => <span key={i}>{i > 0 && <i>{plan.type === "馬単" || plan.type === "3連単" ? "→" : "-"}</i>}
              <small>{tk.marks[i] ?? ""}</small>{n}</span>)}</span>
            <span className="mark-bet-prob">{(tk.prob * 100).toFixed(1)}%</span>
            <span className="mark-bet-odds">{betOdds(plan.type, tk.key) ?? (plan.type === "馬単" ? "オッズなし" : "-")}
              {tk.ev != null && <small className={tk.ev >= 1 ? "ev-hi" : ""}>期待値 {tk.ev.toFixed(2)}</small>}</span>
            {tk.belowThreshold && <small className="bet-below">基準未満（重賞のため表示）</small>}
          </li>)}</ul>}
          {betMode === "high" && highProbEvidence?.types[plan.type] && <p className="bet-note">過去に確率が{Math.round(HIGH_PROB[plan.type].min * 1000) / 10}%以上だった買い目：1点あたり
            的中率 {Math.round(highProbEvidence.types[plan.type].hit * 1000) / 10}%・回収率 {Math.round(highProbEvidence.types[plan.type].roi * 1000) / 10}%
            <br />しきい値を決めるのに使っていない年（{highProbEvidence.year}年）の成績。確定オッズでの計算
            {(plan.type === "馬連" || plan.type === "3連複") && betPlans.pooled.includes(plan.type) && <><br />{highProbEvidence.year}年は{plan.type}のオッズがないので、3着以内確率から計算した成績（今の計算とは違う）</>}
            {plan.tickets.length > 0 && plan.tickets.every((tk) => tk.belowThreshold) && <><br />この券種の買い目は基準未満なので、この成績は当てはまらない</>}</p>}
          {betMode === "prob" && betAvg(plan.type, "hit_rate") != null && <p className="bet-note">過去（{betYears.join("・")}年の平均、1レース平均 {betAvg(plan.type, "points_per_race")?.toFixed(1)}点）：
            的中したレース {pct(betAvg(plan.type, "hit_rate"))}・回収率 {pct(betAvg(plan.type, "roi"))}</p>}
        </details>)}
        {stars.length > 0 && <details className="mark-bet-card star-bets">
          <summary><b>☆の馬の買い目</b><span>{stars.length}点</span><span className="mark-bet-hit">ワイド・3連複</span></summary>
          <p className="bet-note">☆は人気の割に来やすい穴。ワイドで◎・○と組み、3連複は◎・○と3頭で組む。☆はオッズで決まり、発走5分前と確定で入れ替わることが多い。過去成績は確定オッズで選んだ値なので、実際に買える成績はこれより低い見込み。</p>
          <ul className="star-bet-list">
            <li className="star-bet-row star-bet-heading"><span>券種</span><span>買い目</span><span>オッズ</span><span>過去成績</span></li>
            {stars.map((st) => <li key={st.label} className="star-bet-row">
              <span className="star-bet-type">{st.type}</span>
              <span className="mark-bet-combo">{st.label.replace(/^(ワイド|3連複)\s*/, "")}</span>
              <span className="mark-bet-odds">{st.odds ?? "-"}</span>
              <span className="star-bet-history">{extraAvg(st.kind) ?? "-"}</span>
            </li>)}
          </ul>
        </details>}
        {betMode !== "high" && <p className="bet-note">{betMode === "prob" ? <>当たる確率を優先した買い目で、<b className="bet-warn">回収率は過去どの券種も 70〜80% 台（100% は超えていない）</b>。</>
          : <><b className="bet-warn">期待値順は過去の成績が3か月分しかない</b>（AI成績のページで見られる）。馬連・3連複は確率をオッズから出すので、期待値が1を超えることは少ない。ほかの券種も、期待値が1を超えていても、確率の見込みのずれでそう見えているだけのことが多い。</>}
          馬単のオッズは取得していない。確率は勝率から1着・2着・3着を順に決める見込み（2着・3着は勝率を少し平らにして計算する Benter の補正）。期待値＝確率×オッズ（1を超えると、見込みどおりなら買うほど得）。</p>}
      </div>}
      <details className="model-note" open>
        <summary>印の意味と過去の成績</summary>
        <p>{MARK_LEGEND}</p>
        {evidence && <><div className="mark-table-wrap">
          <table className="mark-table">
            <thead><tr><th>印</th><th>勝率</th><th>3着内率</th><th>複勝回収率</th></tr></thead>
            <tbody>{AI_MARK_ORDER.map((m) => <tr key={m}>
              <td><b>{m}</b> {MARK_MEANING[m]}</td><td>{pct(avg(m, "win_rate"))}</td><td>{pct(avg(m, "top3_rate"))}</td>
              <td>{pct(avg(m, "place_roi"))}<small>（基準 {pct(avg(m, "place_roi_market_matched"))}）</small></td>
            </tr>)}</tbody>
          </table>
        </div>
        <p>{years.join("・")}年の全レース（前年までで学習したAIで印を付け、確定オッズで計算）の平均。基準は、同じくらいの人気の馬を全部買ったときの複勝回収率。</p>
        {recEvidence?.rec != null && recEvidence.other != null && <p>推奨の△：3着内率 {pct(recEvidence.rec)}（他の△ {pct(recEvidence.other)}）。{years[0]}〜{years[years.length - 1]}年、確定の結果。</p>}</>}
        <p>☆は6番人気以下で、人気薄専用のAI（本体の項目＋オッズ）の3着以内確率がオッズから見た確率の1.2倍以上。△は◎○▲☆の後の残りで3着以内確率6位以内。消は3番人気以内で割高。</p>
        <p className="bet-warn">☆は人気の割に来やすく、基準より複勝回収率が高かった（2024〜2026年、確定オッズ）が、100%を安定して超えてはいない。消は3番人気以内の馬全体（3着内率 約53%）よりはっきり走っていない。</p>
      </details>
    </>}
  </section>;
}

export default function RaceDetailPage() {
  const params = useParams<{ raceId: string }>();
  const raceId = params.raceId;
  const [data, setData] = useState<ResponseData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshing, setRefreshing] = useState(false);
  const [savedAt, setSavedAt] = useState<number | null>(null); // 表示中のデータを取った時刻（端末に保存した分を出しているとき、古さを出す）
  const [cacheChecked, setCacheChecked] = useState(false);
  const [marks, setMarks] = useState<Record<string, string>>({});
  const [activeTab, setActiveTab] = useState<"detail" | "prediction" | "marks">("detail");
  const [predSort, setPredSort] = useState<"number" | "prob" | "top3">("number");
  const [predView, setPredView] = useState<"horse" | "factor">("horse");
  const [factor, setFactor] = useState<string>("能力指数");
  const [assumedGoing, setAssumedGoing] = useState(""); // 想定する馬場（未発表か開催日の前だけ選べる。空 = 想定なし）
  const [goingBusy, setGoingBusy] = useState(false); // 想定の馬場を変えて計算し直している間（画面を暗くしてタップできなくする。2026-12-18、依頼者の指示）
  const [storedOdds, setOdds] = useState<OddsData | null>(null);
  // 枠順の確定前に取ったオッズ（仮の番号）は、確定後は別の馬に付いてしまうので使わない（取り直す）。drawn がない古い保存分は確定後に取ったものとみなす
  const drawnNow = (data?.results ?? []).some((h) => h.raceEntry?.horseNumber != null);
  const odds = storedOdds && (storedOdds.drawn ?? true) === drawnNow ? storedOdds : null;
  const [storedPrevOdds, setPrevOdds] = useState<OddsData | null>(null);
  const oddsRef = useRef<OddsData | null>(null);
  useEffect(() => { oddsRef.current = storedOdds; }, [storedOdds]);
  const prevOdds = odds && storedPrevOdds && (storedPrevOdds.drawn ?? true) === drawnNow ? storedPrevOdds : null;
  const [oddsState, setOddsState] = useState<"idle" | "loading" | "error">("idle");
  const [oddsError, setOddsError] = useState("");
  // 画面を開いたときの自動取得と、画面上部のボタンからの再取得で共用する
  const loadOdds = useCallback(async () => {
    setOddsState("loading"); setOddsError("");
    try {
      const res = await fetch("/api/odds/" + raceId + "?t=" + Date.now(), { cache: "no-store" });
      const json = await res.json() as OddsData & { error?: string };
      if (!res.ok || !json.ok) throw new Error(json.errors?.join(" / ") || json.error || "HTTP " + res.status);
      json.drawn = (dataRef.current?.results ?? []).some((h) => h.raceEntry?.horseNumber != null);
      // 取り直す前の分（端末に保存した今のオッズ）を「前のオッズ」に残す（2026-12-20 依頼者「取り直した時の前後の差」）
      // 前の分は画面が持っている今のオッズ（端末の保存に失敗していても取れる）。まだなければ端末に保存した分
      const before = (oddsRef.current?.raceId === raceId ? oddsRef.current : null) ?? readCachedOdds(raceId);
      if (shouldKeepAsPrev(before, json)) { savePrevOdds(raceId, before); setPrevOdds(before); }
      setOdds(json); saveCachedOdds(raceId, json); setOddsState("idle");
    } catch (err) {
      setOddsState("error"); setOddsError(err instanceof Error ? err.message : "取得に失敗した");
    }
  }, [raceId]);

  const load = useCallback(async (background: boolean, going = ""): Promise<ResponseData | null> => {
    try {
      if (background) setRefreshing(true);
      else setLoading(true);
      setError("");
      const params = new URLSearchParams();
      if (going) params.set("going", going);
      const query = params.toString();
      const response = await fetch("/api/races/" + raceId + (query ? "?" + query : ""), { cache: "no-store" });
      const result = (await response.json()) as ResponseData;
      if (!response.ok || !result.raceConditions || !Array.isArray(result.results)) {
        throw new Error(result.error || "レース情報の取得に失敗しました（HTTP " + response.status + "）");
      }
      const now = Date.now();
      setData(result); setSavedAt(now);
      if (!going) saveCachedRace(raceId, result, now); // 想定馬場での結果は保存しない
      return result;
    } catch (err) {
      const message = err instanceof Error ? err.message : "レース情報の取得に失敗しました。";
      if (background) setError("最新情報の取得に失敗した。表示は前に取った分" + (savedAtRef.current ? "（" + formatSavedAt(savedAtRef.current) + " 取得）" : "") + "。 " + message);
      else setError(message);
      return null;
    } finally { setLoading(false); setRefreshing(false); }
  }, [raceId]);

  const savedAtRef = useRef<number | null>(null);
  useEffect(() => { savedAtRef.current = savedAt; }, [savedAt]);
  // オッズ取得時に、枠順確定前後のどちらの番号で取得したかを判定する
  const dataRef = useRef<ResponseData | null>(null);
  useEffect(() => { dataRef.current = data; }, [data]);

  useEffect(() => {
    if (!/^\d{12}$/.test(raceId)) {
      setError("レースIDが正しくありません。"); setLoading(false); setCacheChecked(true); return;
    }
    setMarks(readMarks(raceId));
    setOdds(readCachedOdds(raceId));
    setPrevOdds(readPrevOdds(raceId));
    const cached = readCachedRace(raceId);
    setCacheChecked(true);
    if (cached) {
      setData(cached.data); setSavedAt(cached.savedAt); savedAtRef.current = cached.savedAt; setLoading(false);
      // 馬番が空の馬がいる（枠順の確定前に保存した）データと、取れなかったページがあるデータは、5分以内でも取り直す
      const noNumber = cached.data.results.some((h) => h.raceEntry && h.raceEntry.horseNumber == null);
      const incomplete = (cached.data.warnings?.length ?? 0) > 0;
      if (noNumber || incomplete || Date.now() - cached.savedAt >= CLIENT_CACHE_TTL_MS) void load(true);
    } else void load(false);
  }, [raceId, load]);

  // 人気の急な変化：odds_snapshots の一番早いオッズと一番新しいオッズの比較（/api/odds-move）。レース詳細とは別に、出馬表が出たあとに読む。
  // 読めないときは何も出さない。オッズを取り直したら、その行が保存されるのを少し待って読み直す
  const [oddsMoves, setOddsMoves] = useState<Record<string, OddsMove>>({});
  const loadOddsMoves = useCallback(async () => {
    try {
      const res = await fetch("/api/odds-move/" + raceId + "?t=" + Date.now(), { cache: "no-store" });
      const json = await res.json() as { ok: boolean; moves?: Record<string, OddsMove> };
      if (json.ok && json.moves) setOddsMoves(json.moves);
    } catch { /* 出さない */ }
  }, [raceId]);
  const movesLoadedRef = useRef(false);
  useEffect(() => {
    if (!data || movesLoadedRef.current) return;
    movesLoadedRef.current = true;
    void loadOddsMoves();
  }, [data, loadOddsMoves]);
  useEffect(() => {
    if (!storedOdds?.fetchedAt || !movesLoadedRef.current) return;
    const t = setTimeout(() => void loadOddsMoves(), 3000);
    return () => clearTimeout(t);
  }, [storedOdds?.fetchedAt, loadOddsMoves]);
  const moveOf = (h: Horse) => h.raceEntry?.horseNumber != null ? oddsMoves[String(h.raceEntry.horseNumber)] : undefined;

  // レースを開いたら、出馬表が出たあとにオッズを1回自動で取る（再取得は画面上部のボタン）
  const autoOddsRef = useRef(false);
  useEffect(() => {
    if (!data || autoOddsRef.current) return;
    autoOddsRef.current = true;
    void loadOdds();
  }, [data, loadOdds]);

  const conditions = data?.raceConditions;
  const rawHorses = useMemo(() => data?.results ?? [], [data]);
  // AIスコアの内訳（SHAP）：内訳を開いたときにだけ /api/shap で計算する。同じ入力のあいだは使い回す
  const [shap, setShap] = useState<{ key: string; groups: Record<string, ShapGroupsData> } | null>(null);
  const [shapState, setShapState] = useState<ShapState>("idle");
  // AIスコアの内訳は勝率のモデルの SHAP（2026-11-29 から。AIスコアが勝率の偏差値になったため）。画面に出す勝率を送る
  const shapRows = useMemo(() => rawHorses.filter((h) => h.prediction?.inputRow && (h.prediction.winProbability ?? 0) > 0)
    .map((h) => ({ key: h.horseId, inputRow: h.prediction!.inputRow!, probability: h.prediction!.winProbability! })), [rawHorses]);
  const shapKey = useMemo(() => JSON.stringify(shapRows), [shapRows]);
  const shapCache = useRef(new Map<string, Record<string, ShapGroupsData>>());
  const loadShap = useCallback(async () => {
    if (!shapRows.length || (shap?.key === shapKey && shapState === "done")) return;
    const hit = shapCache.current.get(shapKey);
    if (hit) { setShap({ key: shapKey, groups: hit }); setShapState("done"); return; }
    setShapState("loading");
    try {
      const res = await fetch("/api/shap", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ rows: shapRows }) });
      const json = await res.json() as { ok: boolean; groups?: Record<string, ShapGroupsData>; error?: string };
      if (!res.ok || !json.ok || !json.groups) throw new Error(json.error || "HTTP " + res.status);
      shapCache.current.set(shapKey, json.groups);
      setShap({ key: shapKey, groups: json.groups }); setShapState("done");
    } catch { setShapState("error"); }
  }, [shapRows, shapKey, shap?.key, shapState]);
  // 入力が変わった（更新・想定馬場・馬体重）ら、表示中の内訳は使わない
  useEffect(() => { if (shap && shap.key !== shapKey) { setShap(null); setShapState("idle"); } }, [shap, shapKey]);
  const horses = useMemo(() => !shap || shap.key !== shapKey ? rawHorses : rawHorses.map((h) => h.prediction && shap.groups[h.horseId]
    ? { ...h, prediction: { ...h.prediction, shapGroups: shap.groups[h.horseId] } } : h), [rawHorses, shap, shapKey]);
  // 2026-12-18（依頼者の指示）：観点別は画面を出したあと裏で先に計算しておく（描画は待たない。サーバーの計算はレースを開くたびに約0.3秒増える）。
  // 裏で取り直している間は、取り直した後の入力で1回だけ計算する（観点別を開いているときは待たない）。失敗したら、観点別の「再試行」か行を開いたときにやり直す
  useEffect(() => {
    if (!data || shapState !== "idle") return;
    if (!refreshing || (activeTab === "prediction" && predView === "factor")) void loadShap();
  }, [data, shapState, refreshing, activeTab, predView, loadShap]);
  const factorScores = useMemo(() => buildFactorScores(horses), [horses]);
  const categoryRanks = useMemo(() => {
    // 各観点：SHAP の寄与を観点ごとに足し、出走馬の中で AIスコアを押し上げた量の順位（app/lib/ml/shapGroups.ts）
    const base = buildCategoryRanks(horses, factorScores, conditions?.distanceMeters ?? null, conditions?.venue ?? null, conditions?.surface ?? null);
    const oldDetail = (horseId: string, label: string) => base.get(horseId)?.find((c) => c.label === label && c.detail !== NO_DATA)?.detail ?? null;
    const rows = horses.filter((h) => h.prediction?.shapGroups);
    const fine = new Map<string, CategoryRank[]>();
    for (const g of SHAP_GROUPS) {
      const vals = rows.map((h) => ({ h, c: h.prediction!.shapGroups!.find((x) => x.group === g) }))
        .filter((x): x is { h: Horse; c: NonNullable<typeof x.c> } => !!x.c && x.c.points != null);
      for (const { h, c } of vals) {
        // 順位は観点の点（その観点が AIスコアを何点動かしたか）の順。点そのものは画面に出さない（2026-12-03、依頼者の指示）
        // 主な項目：短い名前＋出走馬の中の順位を1行ずつ（2026-12-08、依頼者の指示。/api/shap が featureRank.ts で出す）。
        // 血統だけ、得意・苦手の言葉（芝ダ・道悪・距離）を足す
        // 項目が出せないときは理由（データなし・全馬同じ）を出す。空だと押しても開かない（2026-12-10、依頼者の指摘）
        // 2026-12-10（依頼者「表示なしで」）：中の項目の順位は出さない（観点の順位と食い違って見えるため）。
        // 出すのは状態の値（間隔・馬体重など）と、データがないことの知らせだけ
        const items = c.top.filter((t) => t.text != null).map((t) => `${t.label} ${t.text}`);
        if (!items.length && c.note) items.push(...c.note.split("\n").filter((l) => l.includes("データなし")));
        const detail = [...items, g === "血統" ? oldDetail(h.horseId, "血統")?.split(" / ").join("\n") ?? null : null].filter(Boolean).join("\n");
        const list = fine.get(h.horseId) ?? [];
        list.push({ label: g, rank: 1 + vals.filter((x) => x.c.points! > c.points!).length, total: vals.length, detail, points: c.points, type: c.grade ? `評価 ${c.grade}` : typeOf(g, h.prediction!) });
        fine.set(h.horseId, list);
      }
    }
    // 画面は大きなまとまり（app/lib/ml/shapGroups.ts の BIG_GROUP_OF）。点は中の細かい観点の点の合計、順位はその点の順
    const out = new Map<string, CategoryRank[]>();
    for (const big of BIG_GROUPS) {
      const subs = subGroupsOf(big);
      const vals = [...fine.entries()].map(([id, list]) => ({ id, sub: list.filter((c) => subs.includes(c.label as never)) }))
        .filter((x) => x.sub.length > 0).map((x) => ({ ...x, points: x.sub.reduce((a, c) => a + (c.points ?? 0), 0) }));
      for (const v of vals) {
        const list = out.get(v.id) ?? [];
        list.push({ label: big, rank: 1 + vals.filter((x) => x.points > v.points).length, total: vals.length,
          detail: v.sub.length === 1 ? v.sub[0].detail : "", points: v.points,
          // レース条件は全馬同じ値なので、能力指数の順位の計算にだけ入れて一覧には出さない（2026-12-03、依頼者の判断）
          sub: v.sub.filter((c) => c.label !== "レース条件") });
        out.set(v.id, list);
      }
    }
    return out;
  }, [horses, factorScores, conditions?.distanceMeters, conditions?.venue, conditions?.surface]);
  const ranksByScore = useMemo(() => scoreRanks(horses), [horses]);
  // 3着内率順（2026-12-16 依頼者「3着内率順でも出せるように」）。同じ確率は馬番の小さい順、確率なしは最後
  const top3Of = (h: Horse) => h.prediction?.probability ?? -1;
  const byNumber = (a: Horse, b: Horse) => (a.raceEntry?.horseNumber ?? 999) - (b.raceEntry?.horseNumber ?? 999);
  const sortedHorses = useMemo(() => [...horses].sort((a, b) => predSort === "prob"
    ? (ranksByScore.get(a.horseId) ?? 999) - (ranksByScore.get(b.horseId) ?? 999)
    : predSort === "top3" ? (top3Of(b) - top3Of(a)) || byNumber(a, b)
    : byNumber(a, b)), [horses, predSort, ranksByScore]);
  const horseOdds = useMemo(() => horseOddsOf(horses.map((h) => ({ id: h.horseId, num: oddsNum(h.raceEntry) })), odds), [odds, horses]);
  const prevHorseOdds = useMemo(() => horseOddsOf(horses.map((h) => ({ id: h.horseId, num: oddsNum(h.raceEntry) })), prevOdds), [prevOdds, horses]);
  // 発走時刻（日本時間）。オッズの取り直しのすすめ（案9）に使う
  const startAt = conditions?.date && conditions.startTime ? new Date(`${conditions.date}T${conditions.startTime.padStart(5, "0")}:00+09:00`) : null;
  // AI予想タブの目安（妙味あり・妥当・割高）。AI の確率（合計をそろえる前）と単勝オッズから（app/lib/market.ts の valueLabels）
  const values = useMemo(() => {
    const model = data?.ml?.valueModel;
    if (!odds || !model) return null;
    const base = new Map(horses.filter((h) => h.prediction && oddsNum(h.raceEntry) != null)
      .map((h) => [oddsNum(h.raceEntry)!, h.prediction!.baseProbability]));
    return valueLabels(base, odds.win, model);
  }, [odds, horses, data?.ml?.valueModel]);
  // AI印の☆：人気薄専用の2段目（/api/longshot）。オッズを取ったら、各馬の入力と確率を送って倍率をもらう
  const [longshot, setLongshot] = useState<Map<number, number> | null>(null);
  const [longshotError, setLongshotError] = useState(false); // ☆の計算（/api/longshot）に失敗した（☆なしで出している）
  useEffect(() => {
    setLongshot(null); setLongshotError(false);
    const rows = horses.filter((h) => h.prediction?.inputRow && h.prediction.baseWinProbability != null && oddsNum(h.raceEntry) != null)
      .map((h) => ({ n: oddsNum(h.raceEntry)!, x: h.prediction!.inputRow!, top3: h.prediction!.baseProbability, win: h.prediction!.baseWinProbability! }));
    if (!odds || rows.length < 3 || !data?.ml?.longshotReady) return;
    const winOdds = Object.fromEntries(rows.filter((r) => odds.win[String(r.n)]?.min).map((r) => [r.n, odds.win[String(r.n)].min]));
    let cancelled = false;
    fetch("/api/longshot", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ rows, odds: winOdds }) })
      .then((res) => (res.ok ? res.json() : null))
      .then((json: { ok: boolean; horses: Record<string, { ratio: number }> } | null) => {
        if (cancelled) return;
        if (json?.ok) setLongshot(new Map(Object.entries(json.horses).map(([n, v]) => [Number(n), v.ratio])));
        else setLongshotError(true);
      })
      .catch(() => { if (!cancelled) setLongshotError(true); }); // ☆なしで続ける（画面に注意を出す）
    return () => { cancelled = true; };
  }, [odds, horses, data?.ml?.longshotReady]);
  // 的中期待度（2026-12-11、依頼者の提案）：1〜3着がすべて印の馬（消を除く）になる確率。買い目タブと同じ印・強さで計算し、レース条件の右に出す
  const confidence = useMemo(() => {
    const ph = horses.filter((h) => h.prediction?.probability != null && h.raceEntry?.horseNumber != null)
      .map((h) => ({ id: h.horseId, num: h.raceEntry!.horseNumber!, top3: h.prediction!.probability, baseWin: h.prediction!.baseWinProbability ?? null }));
    const mk = planMarks(ph, odds, values, longshot, horseOdds, data?.ml?.valueModel?.win ?? null);
    return raceConfidence(ph, mk, planBets(ph, mk, horseOdds, odds, values));
  }, [horses, odds, values, longshot, horseOdds, data?.ml?.valueModel]);
  useEffect(() => { saveConfidence(raceId, confidence); }, [raceId, confidence]);
  const predictedCount = horses.filter((h) => h.prediction).length;
  const scores = useMemo(() => scoreDeviations(horses), [horses]);
  const evidence = data?.ml?.valueModel?.evidence;
  const evidenceYear = evidence ? Object.keys(evidence).sort().at(-1) : undefined;
  const handleMarkChange = (horseId: string, mark: string) => {
    setMarks((current) => {
      const next = { ...current };
      if (mark) next[horseId] = mark; else delete next[horseId];
      saveMarks(raceId, next); return next;
    });
  };

  return <main className="race-detail-shell">
    {!data && (loading || !cacheChecked) && <LoadingScreen />}
    {goingBusy && <BusyOverlay />}
    {!data && !loading && error && <div className="state-panel error-panel"><b>レース情報を取得できませんでした</b><p>{error}</p></div>}
    {data && conditions && <>
      <header className="detail-hero">
        <p className="detail-kicker">{formatRaceDate(conditions.date)} {display(conditions.venue)}{display(conditions.raceNumber)}R{conditions.startTime ? ` ・ ${conditions.startTime}発走` : ""}</p>
        <h1>{conditions.raceName || "レース詳細"}</h1>
        <div className="race-info-panel">
          <RaceSpec surface={conditions.surface} meters={conditions.distanceMeters}
            course={[conditions.direction, conditions.courseLayout, conditions.courseLetter ? conditions.courseLetter + "コース" : null].filter(Boolean).join(" ")}
            heads={data.horseCount ? data.horseCount + "頭" : ""}
            weather={conditions.weather ? conditions.weather + (conditions.weatherForecast ? "（予報）" : "") : "未発表"}
            going={data.ml?.goingSource === "user" ? data.ml.announcedGoing ?? "未発表" : conditions.going ?? "未発表"} confidence={confidence} />
          <div className="race-info-footer">
            <div className="race-info-meta">
              {conditions.conditionSource && <span>天候・馬場：{conditions.conditionSource}</span>}
              <span>{formatOddsFetchedAt(odds?.fetchedAt ?? null, odds?.officialTime ?? null)}{refreshing && " ・ 最新情報を確認中"}</span>
              {oddsState === "error" && <span className="bet-warn" role="alert">{odds ? "オッズの取り直しに失敗した（表示は前に取った分）" : "オッズを取れなかった（割高・☆・消・中穴は出せない）"}：{oddsError}</span>}
              {longshotError && <span className="bet-warn" role="alert">☆の計算に失敗した（☆なしで表示）</span>}
            </div>
            <button type="button" className="refresh-button" onClick={() => void loadOdds()} disabled={oddsState === "loading"}>
              {oddsState === "loading" ? <span className="loading-spinner" aria-hidden="true" /> : "↻"} オッズ取得
            </button>
          </div>
          {data.courseTendency && <CourseTendencyBlock t={data.courseTendency} />}
        </div>
        {error && <p className="detail-meta bet-warn" role="status">{error}</p>}
        {(data.warnings?.length ?? 0) > 0 && <div className="heavy-note" role="alert">
          <b>⚠ 一部のデータを取れなかった。取れなかった分は欠けたまま計算しているので、AIの予想・印が変わることがある。</b>
          <ul>{data.warnings!.map((w) => <li key={w}>{w}</li>)}</ul>
          <button type="button" className="retry-button" disabled={refreshing || loading} onClick={() => void load(true, assumedGoing)}>
            {refreshing ? "取り直し中…" : "取り直す"}</button>
        </div>}
      </header>
      <div className="race-tabs" role="tablist" aria-label="レース情報">
        <button type="button" role="tab" aria-selected={activeTab === "detail"} className={"race-tab" + (activeTab === "detail" ? " active" : "")}
          onClick={() => setActiveTab("detail")}>出馬表</button>
        <button type="button" role="tab" aria-selected={activeTab === "prediction"} className={"race-tab" + (activeTab === "prediction" ? " active" : "")}
          onClick={() => setActiveTab("prediction")}>予想結果</button>
        <button type="button" role="tab" aria-selected={activeTab === "marks"} className={"race-tab" + (activeTab === "marks" ? " active" : "")}
          onClick={() => setActiveTab("marks")}>買い目</button>
      </div>
      {activeTab === "detail" && <div role="tabpanel">
        <section className="detail-section">
          <OddsMoveLegend moves={oddsMoves} />
          {horses.map((horse) => <HorseDetailCard key={horse.horseId} horse={horse} odds={horseOdds.get(horse.horseId) ?? null} prevOdds={prevHorseOdds.get(horse.horseId)} raceDate={conditions.date} move={moveOf(horse)}
            mark={marks[horse.horseId] ?? ""} onMarkChange={handleMarkChange} />)}
        </section>
      </div>}
      {activeTab === "marks" && <div role="tabpanel"><MarksPanel horses={horses} inTraining={!!data.ml?.raceInTraining} odds={odds}
        values={values} longshot={longshot} horseOdds={horseOdds} winCoef={data.ml?.valueModel?.win ?? null} evidence={data.ml?.marksEvidence ?? null} betsEvidence={data.ml?.betsEvidence ?? null}
        raceClass={data.raceConditions?.raceClass ?? null} skipClasses={data.ml?.betsSkipClasses ?? ["新馬"]} extras={data.ml?.betsExtras ?? null}
        graded={isGradedRace(data.raceConditions?.grade)} highProbEvidence={data.ml?.highProbEvidence ?? null} /></div>}
      {activeTab === "prediction" && <section className="prediction-panel" role="tabpanel">
        {data.ml?.status === "available" ? <>
          <div className="ai-conditions">
            <span>馬場{data.ml.goingSource === "announced" && !data.ml.goingChangeable ? " " : data.ml.announcedGoing ? "（前日発表 " + data.ml.announcedGoing + "）" : "（想定）"}
              {data.ml.goingSource !== "announced" || data.ml.goingChangeable
                ? <select aria-label="想定する馬場" value={assumedGoing} disabled={refreshing || loading} onChange={(event) => {
                  const going = event.target.value;
                  setAssumedGoing(going); setGoingBusy(true);
                  void load(true, going).finally(() => setGoingBusy(false));
                }}>
                  <option value="">{data.ml.announcedGoing ?? "良"}</option>
                  {["良", "稍重", "重", "不良"].map((going) => <option key={going} value={going}>{going}</option>)}
                </select>
                : <b>{conditions.going ?? "-"}</b>}
            </span>
            {data.ml.pace && <span>想定ペース <b>{data.ml.pace.expected}</b></span>}
          </div>
          {data.ml.raceInTraining && <p className="heavy-note" role="note">
            ⚠ このレースの結果は、すでにAIの学習データに入っている（〜{data.ml.dataUntil}）。答えを見て学習した状態なので、参考として見ること。
          </p>}
          <section className="horse-results-section">
            <div className="results-toolbar">
              <div className="sort-toggle" role="group" aria-label="見方">
                <button type="button" className={predView === "horse" ? "active" : ""} onClick={() => setPredView("horse")}>馬ごと</button>
                <button type="button" className={predView === "factor" ? "active" : ""} onClick={() => setPredView("factor")}>観点別</button>
              </div>
              {predView === "horse" && <div className="sort-toggle" role="group" aria-label="並び順">
                <button type="button" className={predSort === "number" ? "active" : ""} onClick={() => setPredSort("number")}>馬番順</button>
                <button type="button" className={predSort === "prob" ? "active" : ""} onClick={() => setPredSort("prob")}>スコア順</button>
                <button type="button" className={predSort === "top3" ? "active" : ""} onClick={() => setPredSort("top3")}>3着内率順</button>
              </div>}
            </div>
            {predView === "factor" && <FactorView horses={horses} categoryRanks={categoryRanks} factor={factor} onFactor={setFactor} shapState={shapState} onRetry={() => void loadShap()} />}
            {predView === "horse" && <><OddsMoveLegend moves={oddsMoves} />{sortedHorses.map((horse) => <OverallHorseCard key={horse.horseId} horse={horse} move={moveOf(horse)}
              total={predictedCount}
              mark={marks[horse.horseId] ?? ""} onMarkChange={handleMarkChange}
              odds={horseOdds.get(horse.horseId) ?? null} prevOdds={prevHorseOdds.get(horse.horseId)}
              score={scores.get(horse.horseId) ?? null}
              scoreRank={ranksByScore.get(horse.horseId)}
              categories={categoryRanks.get(horse.horseId) ?? []}
              onOpen={() => void loadShap()} shapState={shapState} showTop3={predSort === "top3"} />)}</>}
          </section>
        </> : <p className="state-panel">AI予想は利用できない（モデル未学習、または対象外のレース）。</p>}
      </section>}
    </>}
  </main>;
}

/** レース名の下のレース条件（2026-12-11 依頼者「ラベルを並べるだけでわかりにくい」「脚質の表示のように見やすく」）。
 *  1行目に芝ダ・距離と距離区分（app/lib/distanceCategory.ts）、2行目に項目名つきでコース・頭数・天候・馬場 */
function RaceSpec({ surface, meters, course, heads, weather, going, confidence }: {
  surface: string | null; meters: number | null; course: string; heads: string; weather: string; going: string;
  confidence: RaceConfidence | null;
}) {
  const cat = distanceCategory(meters);
  const items: [string, string][] = ([["コース", course], ["頭数", heads], ["天候", weather], ["馬場", going]] as [string, string][]).filter(([, v]) => v !== "");
  return <div className="race-spec">
    <p className="race-spec-main">
      <b>{surface ?? ""}{meters ? meters + "m" : ""}</b>
      {cat && <span className="race-spec-cat">{cat.label}</span>}
      {confidence && <ConfidenceBadge c={confidence} />}
    </p>
    <dl className="race-spec-grid">
      {items.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
    </dl>
  </div>;
}

/** このコースに向く脚質・枠（2026-12-10 依頼者の指示「何が適した脚質かだけシンプルに」「枠も同じ考えで」「外枠か内枠かも」）。
 *  指数が一番高いものだけ出す。表示だけで予測には使わない（app/lib/courseTendency.ts） */
function CourseTendencyBlock({ t }: { t: CourseTendency }) {
  const best = (items: CourseTendency["styles"]) => items.filter((x) => x.index != null && x.starts > 0).sort((a, b) => b.index! - a.index!)[0];
  const style = best(t.styles), frame = best(t.frames);
  // 内枠＝1〜4枠・外枠＝5〜8枠のどちらの指数が高いか（2026-12-10 依頼者「外枠か内枠かも出したい」）。古い保存分には sides がない
  const side = t.sides ? best(t.sides) : undefined;
  if (!style && !frame) return null;
  return <p className="course-tendency">
    {style && <span>このコースに向く脚質 <b>{style.label}</b></span>}
    {frame && <span>向く枠 <b>{frame.label}</b>{side && <small>（{side.label}が有利）</small>}</span>}
  </p>;
}

/** JRA の各馬ラップタイム（G1 だけ。トラッキングシステムの計測）。前に走った G1 の 200m ごとのラップ・最高速度 */
function JraLapBlock({ runs }: { runs: JraLapRun[] }) {
  const f = (x: number | null) => (x == null ? "-" : x.toFixed(1));
  const rk = (r: number | null, n: number) => (r == null ? "" : `（${r}位/${n}）`);
  return <div className="entry-runs jra-lap">
    <h4>G1 のラップ（JRA 計測）</h4>
    {runs.map((run) => {
      // 終いの形：残り800〜400m の2ハロンと、最後の2ハロン
      const mid2 = run.last4f != null && run.last2f != null ? run.last4f - run.last2f : null;
      return <div className="jra-lap-run" key={run.raceId}>
        <p className="jra-lap-title">{run.date.slice(2)} {run.raceName} <small>{run.distance} {run.going}</small>
          <b>{run.finish ?? "-"}着</b><small>/{run.field}頭</small></p>
        <div className="history-table-wrap">
          <table className="history-table jra-lap-table">
            <thead><tr>{run.lapDistances.map((d, i) => <th key={i}>{d ?? "-"}</th>)}</tr></thead>
            <tbody><tr>{run.laps.map((x, i) => <td key={i}>{f(x)}</td>)}</tr></tbody>
          </table>
        </div>
        <p className="entry-sub">
          前半3F {f(run.first3f)}　上がり3F {f(run.last3f)}{rk(run.rank.last3f, run.field)}
          　残り800〜400m {f(mid2)} → 最後の400m {f(run.last2f)}{rk(run.rank.last2f, run.field)}
        </p>
        <p className="entry-sub">
          最高速度 前半 {f(run.vmaxFront)}km/h{rk(run.rank.vmaxFront, run.field)}　後半 {f(run.vmaxBack)}km/h{rk(run.rank.vmaxBack, run.field)}
          {run.behindAt600 != null && <>　残り600mで先頭から {f(run.behindAt600)}秒</>}
        </p>
        {!run.checked && <p className="entry-sub">※読み取りの確かめで食い違いがあったレース</p>}
      </div>;
    })}
  </div>;
}
