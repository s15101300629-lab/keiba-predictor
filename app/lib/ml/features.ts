// scripts/ml/features.py と同じ定義の特徴量計算。どちらかを変えたら両方合わせ、
// `npm run ml:parity` で Python と一致することを確認すること。

export type Store = {
  lastDate: string;
  // [date, venue, surface, distance, going(-1=不明), field, finish(-1=中止), timeDiff(-1=不明),
  //  pace(0=スロー 1=ミドル 2=ハイ -1=不明), posFirst(最初のコーナーの位置, -1=不明), posLast,
  //  prize(1着賞金・万円), weight(斤量), jockey(names の番号), trainer(names の番号), tidx(タイム指数),
  //  victim(成績表の〔制裁〕で被害馬=1), ab(能力指数), agDev, agRank, earlyGap, fade(推定上がりの指標。scripts/ml/features.py の add_ability),
  //  turn(回り 0=右 1=左 2=直線), sband(直線の区分 0=〜300m 1=〜400m 2=400m〜),
  //  raceId(数値), cStraight(直線 m), cElev(高低差 m), formAt・tm5At(そのレースの前の調子 form_raw・タイム指数の近5走平均), oppForm(そのレースの他の馬の formAt の平均＝相手の強さ)]
  horses: Record<string, [string, number, number, number | null, number, number, number, number, number, number, number,
    number | null, number | null, number, number, number | null, number?,
    (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?,
    (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?,
    // 30〜35：出走レースレベル（2026-12-02）。rlElo・rlElo3・rlAb・rlAb3（その走の他の馬のレース前のレーティング・能力指数の平均・上位3頭の平均）、
    // afterN・afterTop3（その走の他の馬が、その走のあと store の最終日までに走った数・3着以内の数）
    (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?,
    // 36〜40：過去走の人気・調教（2026-12-07。CRIT_POP）。popn（人気）、mktp（市場の勝率）、lodds（log 単勝オッズ）、
    // critAt（そのレースの前の短評の3着内率 crit_rate）、trank（調教評価 A=4〜D=1）
    (number | null)?, (number | null)?, (number | null)?, (number | null)?, (number | null)?][]>;
  // 調教の短評（2026-12-07）：短評 → from より前の合計 [出走数, 3着以内]（base）と、from 以降の日ごと [[日付, 出走数, 3着以内]]（days）
  critic?: { from: string; base: Record<string, [number, number]>; days: Record<string, [string, number, number][]> };
  names?: string[]; // 騎手・調教師名の一覧
  // [date, venue, surface, distance, top3]
  jockeys: Record<string, [string, number, number, number | null, number][]>;
  // [date, venue, top3]
  trainers?: Record<string, [string, number, number][]>;
  // "競馬場-芝ダ-距離" -> [[date, 枠番, 出走数, 3着以内数]]
  courseWaku?: Record<string, [string, number, number, number][]>;
  // 馬主・生産牧場（normOwner でそろえた名前）→ [[日付, 出走数, 3着以内数], ...]（最終日の前年の1月から）
  people?: Record<"owner" | "breeder", Record<string, [string, number, number][]>>;
  // コース×4角の位置："競馬場-芝ダ-距離" → 年 → 帯ごとの [走の数, 3着以内] を並べたもの（10個）
  c4?: Record<string, Record<string, number[]>>;
  // レーティング：馬名 → [全体, 全体の更新日数, 芝, 芝の日数, ダート, ダートの日数]（scripts/ml/features.py の update_ratings。最終日まで）
  ratings?: Record<string, [number, number, number, number, number, number]>;
  // 含水率の平均："競馬場コード-芝ダ" → 年 → その年より前（2020年〜）の平均（scripts/ml/features.py の BABA_MEAN）
  babaMean?: Record<string, Record<string, number>>;
  // 馬のキー → 生まれ年（2026-12-07。同じ馬名の別の馬を分ける。scripts/ml/features.py の split_reused_names）
  horseBirth?: Record<string, number>;
  // 外国馬の扱い（2026-11-26。applyForeign*）。store.json にはなく、data/overseas の別のファイルから足す
  // 短期免許の外国人騎手（成績表で「R.ムーア(英)」の形）の JRA での全部の騎乗 [date, venue, surface, distance, top3]（jockey_career.json）
  jockeyCareer?: Record<string, [string, number, number, number | null, number][]>;
  // 能力指数 → レーティングの初めの値の式（芝ダ別。rating_init.json）
  ratingInit?: Record<string, { elom: [number, number]; elos: [number, number] }> | null;
  foreignTrainingRuns?: number; // 学習データの外国馬の走の数（画面の注意。jockey_career.json）
  // 騎手の直近3年の全騎手の集計（jk3Features）："all"・"c|競馬場|芝ダ|距離"・"v|競馬場|芝ダ" → [[日付, 騎乗数, 3着以内], ...]
  jk3Global?: Record<string, [string, number, number][]>;
  // 系統（父の父）×コース（lineFeatures）：base＝最終日の前の日まで、last＝最終日の分の [走の数, 3着以内]。father＝種牡馬の ID → その父の ID
  line?: { lastDate: string; base: Record<string, [number, number]>; last: Record<string, [number, number]>; father: Record<string, string> };
};

export type RaceInput = {
  date: string; // YYYY-MM-DD
  venue: number; // 場コード 1〜10
  surface: number; // 0=芝 1=ダート
  distance: number | null;
  going: number | null; // 0=良 1=稍重 2=重 3=不良
  fieldSize: number;
  prize1stMan: number | null; // 1着本賞（万円）
  turn?: number | null; // 回り 0=右 1=左 2=直線（courseInfo）
  sband?: number | null; // 直線の区分 0=〜300m 1=〜400m 2=400m〜（courseInfo）
  cStraight?: number | null; cElev?: number | null; cLap?: number | null; // コースの直線・高低差・一周（m。courseInfo）
  // その日の馬場の細かい値（JRA の馬場情報）：芝のクッション値・今回の芝ダの含水率（ゴール前と4コーナーの平均）・芝の使用コース A=0〜D=3
  baba?: { cushion: number | null; moist: number | null; course: number | null } | null;
};

// コースの [直線 m, 高低差 m, 一周 m]。"競馬場-芝0/ダ1-内回り0・外回り1・直線2" → JRA のコース紹介の A コース（scripts/ml/features.py の COURSE）
const COURSE: Record<string, [number, number | null, number | null]> = {
  "1-0-0": [266.1, 0.7, 1640.9], "2-0-0": [262.1, 3.5, 1626.6], "3-0-0": [292.0, 1.9, 1600.0],
  "4-0-0": [358.7, 0.8, 1623.0], "4-0-1": [658.7, 2.2, 2223.0], "4-0-2": [1000.0, null, null],
  "5-0-0": [525.9, 2.7, 2083.1],
  "6-0-0": [310.0, 5.3, 1667.1], "6-0-1": [310.0, 5.3, 1839.7],
  "7-0-0": [412.5, 3.5, 1705.9],
  "8-0-0": [328.4, 3.1, 1782.8], "8-0-1": [403.7, 4.3, 1894.3],
  "9-0-0": [356.5, 1.9, 1689.0], "9-0-1": [473.6, 2.4, 2089.0],
  "10-0-0": [293.0, 3.0, 1615.1],
  "1-1-0": [264.3, 0.9, 1487.0], "2-1-0": [260.3, 3.5, 1475.8], "3-1-0": [295.7, 2.1, 1444.6],
  "4-1-0": [353.9, 0.6, 1472.5], "5-1-0": [501.6, 2.5, 1899.0], "6-1-0": [308.0, 4.5, 1493.0],
  "7-1-0": [410.7, 3.4, 1530.0], "8-1-0": [329.1, 3.0, 1607.6], "9-1-0": [352.7, 1.6, 1517.6],
  "10-1-0": [291.3, 2.9, 1445.4],
};
const SIMILAR_STRAIGHT = 50;
const FORM_SCALE = 6; // 直接対決：調子（0〜1）の差 → 先着の見込み（ロジスティック）の傾き
const straightBand = (st: number) => (st < 300 ? 0 : st < 400 ? 1 : 2);
const elevBand = (e: number | null) => (e === null ? null : e < 2.0 ? 0 : e < 3.5 ? 1 : 2);

/** 回り（"右"・"左"・"直線"）と外回りか → 回り・直線の区分・直線・高低差・一周. features.py の course_info と同じ. */
export function courseInfo(venue: number, surface: number, direction: string | null, outer: boolean):
  { turn: number | null; sband: number | null; cStraight: number | null; cElev: number | null; cLap: number | null } {
  const turn = direction === "右" ? 0 : direction === "左" ? 1 : direction === "直線" ? 2 : null;
  const layout = surface === 1 ? 0 : direction === "直線" ? 2 : outer ? 1 : 0;
  const c = COURSE[`${venue}-${surface}-${layout}`] ?? COURSE[`${venue}-${surface}-0`]; // 表にない組み合わせは内回り
  return c ? { turn, sband: straightBand(c[0]), cStraight: c[0], cElev: c[1], cLap: c[2] }
    : { turn, sband: null, cStraight: null, cElev: null, cLap: null };
}

export type RunnerInput = {
  horse: string;
  jockeyKey: string | null; // normJockey 済みで store.jockeys のキー
  trainerKey?: string | null; // normJockey 済みで store.trainers のキー
  waku: number | null; umaban: number | null; weight: number | null;
  age: number | null; sex: string | null;
  bodyWeight: number | null; bodyWeightDiff: number | null;
  // 成績表にない過去走（海外のレース）。store.horses と同じ形。アプリだけで使う（学習データにはない）
  extraRuns?: Store["horses"][string];
  trainRank?: number | null; // 調教評価 A=4〜D=1（netkeiba の調教ページ）。なければ null
  critic?: string | null; // 調教の短評（netkeiba の調教ページ。「動き軽快」など）。なければ null
  // 血統（app/lib/pedigree.ts の pedigreeModelValues。父・母父・母母父の産駒成績の 50:25:12.5 平均）
  pedigree?: Partial<Record<(typeof PEDIGREE_KEYS)[number], number | null>> | null;
  // 海外の厩舎の馬（netkeiba の厩舎が「海外…」）。レーティングの初めの値・短期免許の騎手の通算成績（runnerFeatures）と、
  // 調教師・馬主・生産者などを日本馬の中央値で埋める（fillForeignPeople）に使う。scripts/ml/features.py の FOREIGN_FIX と同じ
  foreign?: boolean;
  // JRA で乗ったことがない外国人騎手の、海外主要G1の成績から式で出した3着内率（jockey_world.json。features.py の jockey_world_target）
  jockeyWorldTarget?: number | null;
  // ロンジンワールドベストレースホースランキングに載っている外国馬のレーティング（wbrr.json。features.py の WBRR）
  wbrr?: { elom: number; elos: [number, number] } | null;
  owner?: string | null; // 馬主（netkeiba のプロフィール）
  breeder?: string | null; // 生産者（netkeiba のプロフィール「生産者(産地)」。産地の括弧は normOwner で取る）
  sireId?: string | null; // 父・母父の netkeiba の ID（系統×コースの lineFeatures）
  bmsId?: string | null;
  // 系統×コースの値をそのまま使う（一致テストで、store の最終日より前のレースを比べるとき。store には最終日の集計しかないため）
  lineOverride?: Record<string, number> | null;
  // rl_after_* の値をそのまま使う（一致テストで、store の最終日以前のレースを比べるとき。store には最終日までの数しかないため）
  rlAfterOverride?: Record<string, number> | null;
};

const HEAD_COUNT_NOTE = /[（(][0-9０-９]+頭[）)]/g;
const FOREIGN_NAME = /^([^（(]+)[（(]+[A-Za-z]/;
const TRAILING_NOTE = /[（(][^（）()]*[）)]$/;

/** 同じ文字列が4回続く変換の誤りを1回にする（scripts/ml/features.py の collapse4）. */
export function collapse4(s: string): string {
  const ch = [...s];
  if (ch.length === 0 || ch.length % 4) return s;
  const q = ch.slice(0, ch.length / 4).join("");
  return q.repeat(4) === s ? q : s;
}

/** 馬名をそろえる。scripts/ml/features.py の clean_horse_name と同じ規則：「（12頭）」を外し、外国馬の
 * 「カランダガン（Calandagan（IRE））（仏）」はカナだけにする。カナが2回続く変換の誤りは1回にする。
 * 末尾の括弧（地方の所属・改名前の名前）を外し、4回続く変換の誤りは1回にする（2026-12-07）. */
export function cleanHorseName(name: string): string {
  let s = name.replace(HEAD_COUNT_NOTE, "").trim();
  const m = s.match(FOREIGN_NAME);
  if (m) {
    const ch = [...m[1].trim()];
    const h = Math.floor(ch.length / 2);
    s = ch.length % 2 === 0 && ch.slice(0, h).join("") === ch.slice(h).join("") ? ch.slice(0, h).join("") : ch.join("");
  }
  s = s.replace(TRAILING_NOTE, "").trim();
  return collapse4(s);
}

const horseAlias = new WeakMap<Store, Map<string, string>>();
/** netkeiba・JRA の馬名 → store.horses のキー。store が前の規則（英字名・国の付いた馬名）で作られていてもつなぐ.
 * birthYear（レースの年 − 年齢）を渡すと、同じ馬名の別の馬（馬名の再利用。生まれ年が2年以上違う）の過去走をつながない（2026-12-07）. */
export function storeHorseKey(store: Store, name: string, birthYear?: number | null): string {
  const key = storeHorseKeyByName(store, name);
  const by = store.horseBirth?.[key];
  if (birthYear != null && by != null && by - birthYear >= 2) {
    const own = `${cleanHorseName(name)}（${birthYear}年生）`;
    return own; // 前の馬（store では「馬名（2013年生）」）。store に残っていればその走、なければ過去走なし
  }
  if (birthYear != null && by != null && birthYear - by >= 2) return `${cleanHorseName(name)}（${birthYear}年生・新）`; // store にない新しい馬
  return key;
}

function storeHorseKeyByName(store: Store, name: string): string {
  if (store.horses[name]) return name;
  let alias = horseAlias.get(store);
  if (!alias) {
    alias = new Map();
    for (const k of Object.keys(store.horses)) { const c = cleanHorseName(k); if (c !== k && !store.horses[c]) alias.set(c, k); }
    horseAlias.set(store, alias);
  }
  return alias.get(cleanHorseName(name)) ?? name;
}

/** 外国馬の騎手（netkeiba の略記「バルザロー」「ムーア」など）を、短期免許の騎手の通算の表（jockeyCareer）のキーに対応付ける. */
export function resolveCareerJockey(name: string | null | undefined, store: Store, raceDate: string): string | null {
  const n = normJockey(name);
  const career = store.jockeyCareer;
  if (!n || !career) return null;
  if (career[n]) return n;
  // 「Ｌトーレス」のように頭文字があれば頭文字も合わせる（C.トーレスと分ける）。「ムーア」「バルザロー」は名前の頭で合わせる
  const bare = (x: string) => x.replace(/^[A-Za-z]/, "");
  const cands = Object.keys(career).filter((k) => (/^[A-Za-z]/.test(n) ? k.startsWith(n) : bare(k).startsWith(n)))
    .map((k) => ({ k, last: career[k].filter((r) => r[0] < raceDate).at(-1)?.[0] ?? "" }))
    .sort((a, b) => (a.last < b.last ? 1 : a.last > b.last ? -1 : 0));
  if (!cands.length || (cands.length > 1 && cands[0].last === cands[1].last)) return null;
  return cands[0].k;
}

/** 馬主・生産牧場の名前をそろえる。scripts/ml/features.py の norm_owner と同じ. */
export function normOwner(name: string | null | undefined): string {
  if (!name) return "";
  let s = name.normalize("NFKC").replace(/\((?!株|有)[^()]*\)$/, "");
  for (const x of [" ", "\u3000", "氏", "(株)", "(有)", "株式会社", "有限会社"]) s = s.split(x).join("");
  return s;
}

export const TRAIN_RANK: Record<string, number> = { A: 4, B: 3, C: 2, D: 1 };

export type Features = Record<string, number>;

export const FORM_RUNS = 5;
export const NIGE_CAND_RATE = 0.4; // 近5走で最初のコーナー1番手が4割以上 → 逃げ候補
export const FRONT_RATIO = 1 / 3; // 最初のコーナーで前3分の1 → 先行
export const TIME_DIFF_SCALE = 2;
export const AB_RUNS = 5; // 能力指数・推定上がりは、今回と同じ芝ダの過去走（指数がある走）の新しい順に最大5走
export const AB_DECAY = 0.8;
// 距離で重み付けした能力指数（scripts/ml/features.py の ABDIST_FEATURES）
const ABD_RUNS = 10;
const ABD_SCALE = 400;
const ABD_NEAR = 400;
// 血統（app/lib/pedigree.ts の PEDIGREE_ALL_FEATURES と同じ並び）
const PEDIGREE_KEYS = ["ped_heavy", "ped_wet", "ped_top3", "ped_dist", "pb_band_top3", "pb_going_top3", "pb_win", "pb_recent_top3", "pb_f_band_top3"] as const;
const INDEX_RUNS = 20; // 4つの指数の「ふだんの能力」・条件ごとの走は、同じ芝ダの指数がある走の新しい順に最大20走
const INDEX_SHRINK = 2; // 条件適性 = その条件での（指数 − ふだんの能力）の合計 ÷ (走数 + 2)
const LAYOFF_DAYS = 90; // 直近加重平均の重み 0.8^k
const AGARI_KEYS = ["ag_dev", "ag_rank", "early_gap", "fade"] as const;
const AGARI_LOWER_BETTER = new Set(["ag_rank", "early_gap", "fade"]);
const SEX: Record<string, number> = { "牡": 0, "牝": 1, "セ": 2 };

export function normJockey(name: string | null | undefined): string {
  if (!name) return "";
  const s = name.normalize("NFKC").split("(")[0];
  return [...s].filter((ch) => !" .・　".includes(ch)).join("");
}

/** netkeiba の略記（例: 岩田望, ルメール, Ｃデムーロ）を成績表の騎手名に対応付ける. */
export function resolveJockey(name: string | null | undefined, store: Store, raceDate: string): string | null {
  const n = normJockey(name);
  if (!n) return null;
  if (store.jockeys[n]) return n;
  const year = raceDate.slice(0, 4);
  const candidates = Object.keys(store.jockeys)
    .filter((key) => key.startsWith(n) || key.endsWith(n))
    .map((key) => ({ key, rides: store.jockeys[key].filter((r) => r[0].slice(0, 4) === year && r[0] < raceDate).length }))
    .sort((a, b) => b.rides - a.rides);
  if (!candidates.length) return null;
  if (candidates.length > 1 && candidates[0].rides === candidates[1].rides) return null;
  return candidates[0].key;
}

export function runComponents(finish: number | null, field: number, timeDiff: number | null): [number, number] {
  if (finish === null || field <= 1) return [0, 0];
  const finishC = 1 - (finish - 1) / (field - 1);
  if (timeDiff === null) return [finishC, 0];
  return [finishC, Math.min(1, Math.max(0, 1 - timeDiff / TIME_DIFF_SCALE))];
}

const rate = (top3: number, n: number) => (n ? top3 / n : NaN);
const daysBetween = (a: string, b: string) => Math.round((Date.parse(b) - Date.parse(a)) / 86400000);

/** store の過去走に、成績表にない過去走（海外）を日付順に足す. */
function horseRuns(store: Store, horse: string, extra?: Store["horses"][string]): Store["horses"][string] {
  const base = store.horses[horse] ?? [];
  return extra?.length ? [...base, ...extra].sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)) : base;
}

function horseFeatures(store: Store, race: RaceInput, horse: string, extra?: Store["horses"][string]): Features {
  const runs = horseRuns(store, horse, extra)
    .filter((r) => r[0] < race.date)
    .map((r) => ({
      date: r[0], venue: r[1], surface: r[2], distance: r[3],
      going: r[4] < 0 ? null : r[4], field: r[5],
      finish: r[6] < 0 ? null : r[6], timeDiff: r[7] < 0 ? null : r[7],
      pace: r[8] < 0 ? null : r[8], posFirst: r[9] > 0 ? r[9] : null, posLast: r[10] > 0 ? r[10] : null,
      prize: r[11] ?? null, weight: r[12] ?? null, tidx: r[15] ?? null, victim: r[16] ?? 0,
      ab: r[17] ?? null, ag_dev: r[18] ?? null, ag_rank: r[19] ?? null, early_gap: r[20] ?? null, fade: r[21] ?? null,
      turn: r[22] ?? null, sband: r[23] ?? null, cStraight: r[25] ?? null, cElev: r[26] ?? null,
    }));
  const f: Features = { n_prior: runs.length };
  if (runs.length) {
    f.days_since_last = daysBetween(runs[runs.length - 1].date, race.date);
    const comps = runs.slice(-FORM_RUNS).map((r) => runComponents(r.finish, r.field, r.timeDiff));
    let finishSum = 0;
    let timeSum = 0;
    for (const c of comps) { finishSum += c[0]; timeSum += c[1]; }
    f.form_finish_mean = finishSum / comps.length;
    f.form_time_mean = timeSum / comps.length;
    f.form_raw = (f.form_finish_mean + f.form_time_mean) / 2;
    [f.last1_finish_c, f.last1_time_c] = comps[comps.length - 1];
  } else {
    for (const k of ["days_since_last", "form_finish_mean", "form_time_mean", "form_raw", "last1_finish_c", "last1_time_c"]) f[k] = NaN;
  }
  const agg = (prefix: string, cond: (r: (typeof runs)[number]) => boolean) => {
    const sel = runs.filter(cond);
    const top3 = sel.filter((r) => r.finish !== null && r.finish <= 3).length;
    f[prefix + "_n"] = sel.length;
    f[prefix + "_top3"] = rate(top3, sel.length);
  };
  const s = race.surface;
  const d = race.distance;
  agg("surface", (r) => r.surface === s);
  agg("dist", (r) => r.surface === s && d !== null && r.distance !== null && Math.abs(r.distance - d) <= 200);
  agg("venue", (r) => r.surface === s && r.venue === race.venue);
  agg("heavy", (r) => r.surface === s && r.going !== null && r.going >= 2); // 道悪補正の判定用（モデルの入力ではない）
  agg("wet", (r) => r.surface === s && r.going !== null && r.going >= 1); // 稍重以上（モデルの入力）
  agg("hp", (r) => r.pace === 2);
  agg("sp", (r) => r.pace === 0);

  // クラスの上下（今回の1着賞金 ÷ 前走 / 近5走平均）
  const todayPrize = race.prize1stMan;
  const prizes = runs.slice(-FORM_RUNS).map((r) => r.prize).filter((p): p is number => !!p);
  const lastPrize = runs.length ? runs[runs.length - 1].prize : null;
  f.prize_ratio_last = todayPrize && lastPrize ? todayPrize / lastPrize : NaN;
  let prizeSum = 0;
  for (const p of prizes) prizeSum += p;
  f.prize_ratio_mean5 = todayPrize && prizes.length ? todayPrize / (prizeSum / prizes.length) : NaN;
  // 前走からの変化（騎手の乗り替わり・斤量は runnerFeatures で計算）
  if (runs.length) {
    const last = runs[runs.length - 1];
    f.dist_change = d !== null && last.distance !== null ? d - last.distance : NaN;
    f.surface_change = last.surface !== s ? 1 : 0;
  } else {
    f.dist_change = NaN;
    f.surface_change = NaN;
  }
  // 不利（前走で被害馬になったか・近5走で被害馬になった回数）
  f.last1_victim = runs.length ? runs[runs.length - 1].victim : NaN;
  f.victim_n5 = runs.length ? runs.slice(-FORM_RUNS).reduce((sum, r) => sum + r.victim, 0) : NaN;
  // タイム指数（近5走）
  const tx = runs.slice(-FORM_RUNS).map((r) => r.tidx).filter((t): t is number => t !== null);
  let txSum = 0;
  for (const t of tx) txSum += t;
  f.tidx_mean5 = tx.length ? txSum / tx.length : NaN;
  f.tidx_best5 = tx.length ? Math.max(...tx) : NaN;
  f.tidx_last1 = runs.length && runs[runs.length - 1].tidx !== null ? runs[runs.length - 1].tidx! : NaN;

  // 能力指数・推定上がり（今回と同じ芝ダで指数がある走、新しい順に最大5走）
  const prev = runs.filter((r) => r.surface === s && r.ab !== null).slice(-AB_RUNS).reverse();
  for (const [k, v] of Object.entries(summarizeAbility(prev.map((r) => r.ab!)))) f["ab_" + k] = v;
  const ag = prev.filter((r) => r.ag_dev !== null);
  for (const key of AGARI_KEYS) {
    const vals = ag.map((r) => r[key]!);
    f[key + "_wmean"] = summarizeAbility(vals).wmean;
    f[key + "_best"] = vals.length ? (AGARI_LOWER_BETTER.has(key) ? Math.min(...vals) : Math.max(...vals)) : NaN;
  }

  // 距離で重み付けした能力指数（features.py の ABDIST_FEATURES）
  const dw = runs.filter((r) => r.surface === s && r.ab !== null && r.distance).slice(-ABD_RUNS).reverse();
  f.abd_w = NaN;
  f.abn_w = NaN;
  if (dw.length && d) {
    let ws = 0;
    let wv = 0;
    dw.forEach((x, k) => { const w = AB_DECAY ** k * Math.exp(-Math.abs(d - x.distance!) / ABD_SCALE); ws += w; wv += w * x.ab!; });
    f.abd_w = wv / ws;
    const near = dw.filter((x) => Math.abs(d - x.distance!) <= ABD_NEAR).slice(0, AB_RUNS);
    if (near.length) {
      let ns = 0;
      let nv = 0;
      near.forEach((x, k) => { const w = AB_DECAY ** k; ns += w; nv += w * x.ab!; });
      f.abn_w = nv / ns;
    }
  }

  Object.assign(f, indexFeatures(runs, race));
  Object.assign(f, similarCourseFeatures(runs, race));

  // 脚質・位置取り（近5走のうち通過順位がある走）
  const pos = runs.slice(-FORM_RUNS).filter((r) => r.posFirst && r.posLast && r.field);
  if (pos.length) {
    let first = 0;
    let last = 0;
    for (const r of pos) first += r.posFirst! / r.field;
    for (const r of pos) last += r.posLast! / r.field;
    f.pos_first_mean = first / pos.length;
    f.pos_last_mean = last / pos.length;
    f.nige_rate = pos.filter((r) => r.posFirst === 1).length / pos.length;
    f.senko_rate = pos.filter((r) => r.posFirst! / r.field <= FRONT_RATIO).length / pos.length;
  } else {
    for (const k of ["pos_first_mean", "pos_last_mean", "nige_rate", "senko_rate"]) f[k] = NaN;
  }
  return f;
}

export type JockeyStats = { n: number; top3: number; venueN: number; venueTop3: number; courseN: number; courseTop3: number; pyN: number; pyTop3: number };

/** 今年（レースと同じ暦年）のレース日より前の騎乗を集計. */
export function jockeyStats(store: Store, race: RaceInput, jockeyKey: string | null): JockeyStats {
  const year = race.date.slice(0, 4);
  const rides = (jockeyKey ? store.jockeys[jockeyKey] ?? [] : [])
    .filter((r) => r[0] < race.date && r[0].slice(0, 4) === year);
  const count = (cond: (r: (typeof rides)[number]) => boolean) => {
    const sel = rides.filter(cond);
    return [sel.length, sel.reduce((sum, r) => sum + r[4], 0)];
  };
  const [n, top3] = count(() => true);
  const [venueN, venueTop3] = count((r) => r[1] === race.venue);
  const [courseN, courseTop3] = count((r) => r[1] === race.venue && r[2] === race.surface && r[3] === race.distance);
  const prevYear = String(Number(year) - 1);
  const prev = (jockeyKey ? store.jockeys[jockeyKey] ?? [] : []).filter((r) => r[0] < race.date && r[0].slice(0, 4) === prevYear);
  return { n, top3, venueN, venueTop3, courseN, courseTop3, pyN: prev.length, pyTop3: prev.reduce((a, r) => a + r[4], 0) };
}

/** netkeiba の厩舎表記（例: 栗東中村）を成績表の調教師名に対応付ける。同じ苗字の調教師がいるので、まずその馬の前走の調教師と照合する. */
export function resolveTrainer(name: string | null | undefined, store: Store, raceDate: string, horse: string): string | null {
  const n = normJockey((name ?? "").replace(/^(美浦|栗東|地方|海外)/, ""));
  if (!n) return null;
  const runs = (store.horses[horse] ?? []).filter((r) => r[0] < raceDate);
  // netkeiba は名前の途中を略すことがある（「手塚久」＝手塚貴久）。頭の文字が同じで、略した名前の文字が順に全部入っていれば同じ人とみる（2026-11-26）
  const abbrevOf = (full: string) => {
    if (!full || full[0] !== n[0]) return false;
    let j = 0;
    for (const ch of full) if (ch === n[j]) j++;
    return j === n.length;
  };
  for (let i = runs.length - 1; i >= 0; i--) {
    const t = store.names?.[runs[i][14]] ?? "";
    if (t && (t === n || t.startsWith(n))) return t;
  }
  for (let i = runs.length - 1; i >= 0; i--) {
    const t = store.names?.[runs[i][14]] ?? "";
    if (abbrevOf(t)) return t;
  }
  const trainers = store.trainers ?? {};
  if (trainers[n]) return n;
  const year = raceDate.slice(0, 4);
  const candidates = Object.keys(trainers).filter((k) => k.startsWith(n))
    .map((key) => ({ key, n: trainers[key].filter((r) => r[0].slice(0, 4) === year && r[0] < raceDate).length }))
    .sort((a, b) => b.n - a.n);
  if (!candidates.length || (candidates.length > 1 && candidates[0].n === candidates[1].n)) return null;
  return candidates[0].key;
}

export type TrainerStats = { n: number; top3: number; venueN: number; venueTop3: number; pyN: number; pyTop3: number };

/** 今年（レースと同じ暦年）のレース日より前の出走を集計. */
export function trainerStats(store: Store, race: RaceInput, trainerKey: string | null | undefined): TrainerStats {
  const year = race.date.slice(0, 4);
  const entries = (trainerKey ? store.trainers?.[trainerKey] ?? [] : []).filter((r) => r[0] < race.date && r[0].slice(0, 4) === year);
  const venue = entries.filter((r) => r[1] === race.venue);
  const prevYear = String(Number(year) - 1);
  const prev = (trainerKey ? store.trainers?.[trainerKey] ?? [] : []).filter((r) => r[0] < race.date && r[0].slice(0, 4) === prevYear);
  return {
    n: entries.length, top3: entries.reduce((a, r) => a + r[2], 0),
    venueN: venue.length, venueTop3: venue.reduce((a, r) => a + r[2], 0),
    pyN: prev.length, pyTop3: prev.reduce((a, r) => a + r[2], 0),
  };
}

/** 同じコースでの今回の枠の成績: 出走数と、3着内率 − コース全体の3着内率. */
export function wakuCourse(store: Store, race: RaceInput, waku: number | null): { n: number; diff: number } {
  const entries = (store.courseWaku?.[`${race.venue}-${race.surface}-${race.distance}`] ?? []).filter((e) => e[0] < race.date);
  if (!waku || !entries.length) return { n: 0, diff: NaN };
  let n = 0, t = 0, totalN = 0, totalT = 0;
  for (const e of entries) {
    totalN += e[2]; totalT += e[3];
    if (e[1] === waku) { n += e[2]; t += e[3]; }
  }
  return { n, diff: n && totalN ? t / n - totalT / totalN : NaN };
}

type IndexRun = {
  date: string; venue: number; surface: number; distance: number | null; going: number | null; field: number;
  pace: number | null; posFirst: number | null; ab: number | null; turn: number | null; sband: number | null;
};

const meanOf = (xs: number[]) => {
  if (!xs.length) return NaN;
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
};

/** 能力指数をもとにした4つの指数（成長・条件適性・展開適性）. features.py の index_features と同じ. */
function indexFeatures(runs: IndexRun[], race: RaceInput): Features {
  const past = runs.filter((r) => r.ab !== null);
  const info: [number | null, number | null][] = past.map((r, i) => {
    const p = i ? past[i - 1] : null;
    const ch = p === null || !p.distance || !r.distance ? null : r.distance > p.distance ? 1 : r.distance < p.distance ? -1 : 0;
    return [ch, p === null ? null : daysBetween(p.date, r.date)];
  });
  const sameIdx = past.map((r, i) => (r.surface === race.surface ? i : -1)).filter((i) => i >= 0).reverse();
  const same = sameIdx.map((i) => past[i]);
  const ab = same.map((r) => r.ab!);
  const f: Features = {};
  const usual = meanOf(ab.slice(0, INDEX_RUNS));
  // 成長
  f.g_last2 = ab.length >= 2 ? ab[0] - ab[1] : NaN;
  f.g_m3_m10 = ab.length >= 4 ? meanOf(ab.slice(0, 3)) - meanOf(ab.slice(0, 10)) : NaN;
  f.g_last_best = ab.length ? ab[0] - Math.max(...ab.slice(0, 10)) : NaN;
  let k = 0;
  while (k + 1 < ab.length && ab[k] > ab[k + 1]) k++;
  f.g_up_streak = ab.length ? k : NaN;
  const lay: number[] = [];
  for (let j = 0; j + 1 < ab.length; j++) {
    const gap = info[sameIdx[j]][1];
    if (gap !== null && gap >= LAYOFF_DAYS) lay.push(ab[j] - ab[j + 1]);
  }
  f.g_layoff = meanOf(lay);
  // 条件適性
  const s20 = same.slice(0, INDEX_RUNS).map((r, j) => [r, sameIdx[j]] as const);
  const d = race.distance;
  const wet = race.going !== null && race.going >= 1;
  const last = past.length ? past[past.length - 1] : null;
  const change = last === null || !d || !last.distance ? null : d > last.distance ? 1 : d < last.distance ? -1 : 0;
  const pick = (cond: (r: IndexRun, i: number) => boolean) => s20.filter(([r, i]) => cond(r, i)).map(([r]) => r.ab!);
  const groups: Record<string, number[]> = {
    dist: pick((r) => !!d && !!r.distance && Math.abs(r.distance - d) <= 200),
    venue: pick((r) => r.venue === race.venue),
    shape: pick((r) => race.sband != null && r.sband === race.sband),
    going: pick((r) => r.going !== null && (r.going >= 1) === wet),
    turn: pick((r) => race.turn != null && r.turn === race.turn),
    change: pick((_, i) => change !== null && info[i][0] === change),
  };
  const fit = (sel: number[]): [number, number] => {
    if (!sel.length || Number.isNaN(usual)) return [NaN, sel.length];
    let s = 0;
    for (const x of sel) s += x - usual;
    return [s / (sel.length + INDEX_SHRINK), sel.length];
  };
  for (const [key, sel] of Object.entries(groups)) [f["fit_" + key], f["fit_" + key + "_n"]] = fit(sel);
  const allab = past.slice(-INDEX_RUNS).map((r) => r.ab!);
  f.fit_surface = ab.length && allab.length ? usual - meanOf(allab) : NaN;
  let adj = 0;
  for (const key of ["dist", "venue", "going"]) if (!Number.isNaN(f["fit_" + key])) adj += f["fit_" + key];
  f.cond_ab = Number.isNaN(usual) ? NaN : usual + adj;
  // 展開適性
  [f.pace_hi, f.pace_hi_n] = fit(pick((r) => r.pace === 2));
  [f.pace_sl, f.pace_sl_n] = fit(pick((r) => r.pace === 0));
  const pos = past.slice(-5).filter((r) => r.posFirst && r.field).map((r) => r.posFirst! / r.field);
  if (pos.length >= 3) {
    const m = meanOf(pos);
    let sq = 0;
    for (const x of pos) sq += (x - m) * (x - m);
    f.pos_std = Math.sqrt(sq / pos.length);
  } else f.pos_std = NaN;
  return f;
}

/** 今回のコースの数値と、同じ芝ダの過去走で 直線が ±50m・直線の区分・高低差の区分・両方が同じコースでの出走数と3着内率. */
function similarCourseFeatures(
  runs: { surface: number; finish: number | null; cStraight: number | null; cElev: number | null }[], race: RaceInput,
): Features {
  const st = race.cStraight ?? null;
  const el = race.cElev ?? null;
  const f: Features = { c_straight: st ?? NaN, c_elev: el ?? NaN, c_lap: race.cLap ?? NaN };
  const prev = runs.filter((r) => r.surface === race.surface && r.cStraight !== null);
  const sb = st !== null ? straightBand(st) : null;
  const eb = st !== null ? elevBand(el) : null;
  const groups: Record<string, typeof prev> = {
    sim_straight: prev.filter((r) => st !== null && Math.abs(r.cStraight! - st) <= SIMILAR_STRAIGHT),
    band_straight: prev.filter((r) => sb !== null && straightBand(r.cStraight!) === sb),
    band_elev: prev.filter((r) => eb !== null && elevBand(r.cElev) === eb),
    band_both: prev.filter((r) => sb !== null && eb !== null && straightBand(r.cStraight!) === sb && elevBand(r.cElev) === eb),
  };
  for (const [key, sel] of Object.entries(groups)) {
    f[key + "_n"] = sel.length;
    f[key + "_top3"] = rate(sel.filter((r) => r.finish !== null && r.finish <= 3).length, sel.length);
  }
  return f;
}

type OppRun = { horse: string; date: string; finish: number | null; timeDiff: number | null; formAt: number | null; tm5At: number | null; raceId: number | null };
const byRaceCache = new WeakMap<Store, Map<number, OppRun[]>>();

/** store の過去走を race_id ごとにまとめる（前走レベル・直接対決用。store ごとに1回だけ作る）. */
function storeByRace(store: Store): Map<number, OppRun[]> {
  let m = byRaceCache.get(store);
  if (m) return m;
  m = new Map();
  for (const [horse, runs] of Object.entries(store.horses)) {
    for (const r of runs) {
      const rid = r[24] ?? null;
      if (rid === null) continue;
      const run: OppRun = { horse, date: r[0], finish: r[6] < 0 ? null : r[6], timeDiff: r[7] < 0 ? null : r[7],
        formAt: r[27] ?? null, tm5At: r[28] ?? null, raceId: rid };
      const list = m.get(rid);
      if (list) list.push(run); else m.set(rid, [run]);
    }
  }
  byRaceCache.set(store, m);
  return m;
}

const orderOf = (finish: number | null) => (finish !== null ? finish : 99); // 中止・不明は最後
// 足す順番で最後の桁が変わらないよう、小さい順に並べてから足す（features.py の _mean と同じ）
const meanOfNullable = (xs: (number | null)[]) => meanOf(xs.filter((x): x is number => x !== null).sort((a, b) => a - b));

/**
 * 前走レベル（前走の相手のそのときの調子・タイム指数、相手の後続成績、先着した／された相手の調子）と、
 * 今回の相手との直接対決. features.py の add_opponent_features と同じ。names は rows と同じ順の馬名.
 * store にない馬（550日より前に最後に走った馬）は数えられない.
 */
export function addOpponentFeatures(store: Store, race: RaceInput, rows: Features[], names: string[]): void {
  const byRace = storeByRace(store);
  const today = new Set(names);
  const runsOf = (h: string): OppRun[] => (store.horses[h] ?? []).filter((r) => r[0] < race.date && (r[24] ?? null) !== null)
    .map((r) => ({ horse: h, date: r[0], finish: r[6] < 0 ? null : r[6], timeDiff: r[7] < 0 ? null : r[7],
      formAt: r[27] ?? null, tm5At: r[28] ?? null, raceId: r[24] ?? null }));
  rows.forEach((f, k) => {
    const h = names[k];
    const runs = runsOf(h);
    if (!runs.length) {
      for (const key of ["lv_field_form", "lv_field_tidx", "lv_after_n", "lv_after_top3", "lv_beaten_form", "lv_lost_form"]) f[key] = NaN;
    } else {
      const prev = runs[runs.length - 1];
      const others = (byRace.get(prev.raceId!) ?? []).filter((o) => o.horse !== h);
      f.lv_field_form = meanOfNullable(others.map((o) => o.formAt));
      f.lv_field_tidx = meanOfNullable(others.map((o) => o.tm5At));
      let n = 0;
      let top3 = 0;
      for (const o of others) {
        for (const x of store.horses[o.horse] ?? []) {
          if (prev.date < x[0] && x[0] < race.date) {
            n++;
            if (x[6] >= 1 && x[6] <= 3) top3++;
          }
        }
      }
      f.lv_after_n = n;
      f.lv_after_top3 = n ? top3 / n : NaN;
      f.lv_beaten_form = meanOfNullable(others.filter((o) => orderOf(o.finish) > orderOf(prev.finish)).map((o) => o.formAt));
      f.lv_lost_form = meanOfNullable(others.filter((o) => orderOf(o.finish) < orderOf(prev.finish)).map((o) => o.formAt));
    }
    let n = 0;
    let ahead = 0;
    const adjs: number[] = [];
    const margins: number[] = [];
    for (const past of runs) {
      for (const o of byRace.get(past.raceId!) ?? []) {
        if (o.horse === h || !today.has(o.horse)) continue;
        if (past.finish === null && o.finish === null) continue;
        n++;
        const won = orderOf(past.finish) < orderOf(o.finish) ? 1 : 0;
        ahead += won;
        const expected = past.formAt === null || o.formAt === null ? 0.5 : 1 / (1 + Math.exp(-FORM_SCALE * (past.formAt - o.formAt)));
        adjs.push(won - expected);
        if (past.timeDiff !== null && o.timeDiff !== null) margins.push(Math.max(-2, Math.min(2, o.timeDiff - past.timeDiff)));
      }
    }
    // 足す順番で最後の桁が変わらないよう、小さい順に並べてから足す（features.py と同じ）
    let adj = 0;
    for (const x of adjs.sort((a, b) => a - b)) adj += x;
    let margin = 0;
    for (const x of margins.sort((a, b) => a - b)) margin += x;
    f.h2h_n = n;
    f.h2h_ahead = n ? ahead / n : NaN;
    f.h2h_adj = n ? adj / n : NaN;
    f.h2h_margin = n ? margin / n : NaN;
  });
}

// 能力指数 ~ 相手の強さ（features.py の STRONG_AB_SLOPE・STRONG_AB_INTERCEPT）
const STRONG_AB_SLOPE = 4.074320892848245;
const STRONG_AB_INTERCEPT = -2.911852114339949;
const PACE_CODE = { "スロー": 0, "ミドル": 1, "ハイ": 2 } as const;

/**
 * 似た条件（同じ芝ダ・距離±200m・馬場の区分（良／稍重以上）が同じ過去走）での実績と、想定ペースも同じ走での実績.
 * features.py の similar_cond_features と同じ。store の走だけを使う（海外の走は入れない）. addFieldFeatures の後に呼ぶ.
 */
export function addSimilarCondFeatures(store: Store, race: RaceInput, rows: Features[], names: string[]): void {
  const d = race.distance;
  const wet = race.going !== null && race.going >= 1;
  rows.forEach((f, k) => {
    const sel = (store.horses[names[k]] ?? []).filter((r) => r[0] < race.date && r[2] === race.surface && r[3] && d !== null
      && Math.abs(r[3] - d) <= 200 && r[4] >= 0 && (r[4] >= 1) === wet);
    const fin = (r: (typeof sel)[number]) => (r[6] < 0 ? null : r[6]);
    const top3 = sel.filter((r) => { const x = fin(r); return x !== null && x <= 3; });
    const ab = sel.map((r) => r[17] ?? null).filter((x): x is number => x !== null);
    f.sc_n = sel.length;
    f.sc_top3 = sel.length ? top3.length / sel.length : NaN;
    f.sc_ab_best = ab.length ? Math.max(...ab) : NaN;
    f.sc_ab_mean = meanOfNullable(ab);
    f.sc_fin_best = sel.length ? Math.max(...sel.map((r) => runComponents(fin(r), r[5], r[7] < 0 ? null : r[7])[0])) : NaN;
    const st = top3.map((r) => r[29] ?? null).filter((x): x is number => x !== null);
    f.sc_strong = st.length ? Math.max(...st) : NaN;
    f.sc_strong_ab = meanOfNullable(sel.filter((r) => (r[17] ?? null) !== null && (r[29] ?? null) !== null)
      .map((r) => r[17]! - (STRONG_AB_SLOPE * r[29]! + STRONG_AB_INTERCEPT)));
    const pace = PACE_CODE[expectedPace(f.field_nige_cands, f.field_front_ratio)];
    const selp = sel.filter((r) => r[8] === pace);
    const abp = selp.map((r) => r[17] ?? null).filter((x): x is number => x !== null);
    f.scp_n = selp.length;
    f.scp_top3 = selp.length ? selp.filter((r) => { const x = fin(r); return x !== null && x <= 3; }).length / selp.length : NaN;
    f.scp_ab_best = abp.length ? Math.max(...abp) : NaN;
  });
}

/** 3番目に高い馬との差・上位3頭の平均との差・上位3頭の平均 − 全体の平均・平均から 0.1 以内の馬の割合（・順位・最高との差）. */
function addTopGap(rows: Features[], key: string, withRank: boolean): void {
  const vals = rows.map((r) => r[key]).filter((x) => !Number.isNaN(x)).sort((a, b) => b - a);
  const m = meanOf(vals);
  const top3 = meanOf(vals.slice(0, 3));
  const third = vals.length >= 3 ? vals[2] : vals.length ? vals[vals.length - 1] : NaN;
  const close = vals.length ? vals.filter((x) => Math.abs(x - m) <= 0.1).length / rows.length : NaN;
  for (const r of rows) {
    const v = r[key];
    const ok = !Number.isNaN(v);
    r[key + "_d3"] = ok ? v - third : NaN;
    r[key + "_dtop3"] = ok ? v - top3 : NaN;
    r[key + "_top3_gap"] = vals.length ? top3 - m : NaN;
    r[key + "_close"] = close;
    if (withRank) {
      r[key + "_rank"] = ok ? (1 + vals.filter((x) => x > v).length) / rows.length : NaN;
      r[key + "_dmax"] = ok ? v - vals[0] : NaN;
    }
  }
}

/** 新しい順の値の列 → 直近加重平均・最高・前走・傾き（古い→新しい、3走以上）・ばらつき（標準偏差、3走以上）・走数. */
export function summarizeAbility(vals: number[]): Record<"wmean" | "best" | "last" | "trend" | "std" | "n", number> {
  const n = vals.length;
  if (!n) return { wmean: NaN, best: NaN, last: NaN, trend: NaN, std: NaN, n: 0 };
  let ws = 0;
  let wv = 0;
  for (let i = 0; i < n; i++) { const w = AB_DECAY ** i; ws += w; wv += w * vals[i]; }
  const out = { wmean: wv / ws, best: Math.max(...vals), last: vals[0], trend: NaN, std: NaN, n };
  if (n >= 3) {
    const xs = vals.map((_, i) => n - 1 - i);
    let mx = 0;
    let my = 0;
    for (let i = 0; i < n; i++) { mx += xs[i]; my += vals[i]; }
    mx /= n;
    my /= n;
    let sxy = 0;
    let sxx = 0;
    let syy = 0;
    for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (vals[i] - my); sxx += (xs[i] - mx) * (xs[i] - mx); syy += (vals[i] - my) * (vals[i] - my); }
    out.trend = sxy / sxx;
    out.std = Math.sqrt(syy / (n - 1));
  }
  return out;
}

/** 出走馬の中での 順位÷頭数・偏差（平均・母標準偏差で標準化）・平均との差・最高との差（・出走馬のばらつき）. */
function addRelative(rows: Features[], key: string, withFstd: boolean): void {
  const vals = rows.map((r) => r[key]).filter((x) => !Number.isNaN(x));
  let sum = 0;
  for (const x of vals) sum += x;
  const m = vals.length ? sum / vals.length : NaN;
  let sq = 0;
  for (const x of vals) sq += (x - m) * (x - m);
  const sd = vals.length > 1 ? Math.sqrt(sq / vals.length) : NaN;
  const top = vals.length ? Math.max(...vals) : NaN;
  for (const r of rows) {
    const v = r[key];
    const ok = !Number.isNaN(v);
    r[key + "_rank"] = ok ? (1 + vals.filter((x) => x > v).length) / rows.length : NaN;
    r[key + "_z"] = ok && sd > 0 ? (v - m) / sd : NaN;
    r[key + "_dmean"] = ok ? v - m : NaN;
    r[key + "_dmax"] = ok ? v - top : NaN;
    if (withFstd) r[key + "_fstd"] = sd;
  }
}

const C4_BINS = 5;
const C4_MIN_RUNS = 200;

/** コース×4角の位置（scripts/ml/features.py の c4_features と同じ）。runs：その馬のレース前の過去走（古い順）. */
function c4Features(store: Store, race: RaceInput, runs: Store["horses"][string]): Features {
  const y = race.date.slice(0, 4);
  const t = Array.from({ length: C4_BINS }, () => [0, 0]);
  for (const [yr, flat] of Object.entries(store.c4?.[`${race.venue}-${race.surface}-${race.distance}`] ?? {})) {
    if (yr < y) for (let b = 0; b < C4_BINS; b++) { t[b][0] += flat[2 * b]; t[b][1] += flat[2 * b + 1]; }
  }
  const pos = runs.slice(-5).filter((r) => r[10] > 0 && r[5] > 0).map((r) => r[10] / r[5]);
  let nAll = 0;
  for (const c of t) nAll += c[0];
  if (nAll < C4_MIN_RUNS || !pos.length) return { c4_rate: NaN, c4_adv: NaN, c4_bias: NaN, c4_n: 0 };
  let ps = 0;
  for (const p of pos) ps += p;
  const pm = ps / pos.length;
  const b = Math.min(C4_BINS - 1, Math.trunc(Math.max(pm - 1e-9, 0) * C4_BINS));
  const rate = t.map((c) => (c[1] + 1) / (c[0] + 5)); // 少ない帯は全体に寄せる
  let tops = 0;
  for (const c of t) tops += c[1];
  const tot = tops / nAll;
  return { c4_rate: rate[b], c4_adv: rate[b] - tot, c4_bias: rate[0] - rate[C4_BINS - 1], c4_n: t[b][0] };
}

export function runnerFeatures(store: Store, race: RaceInput, runner: RunnerInput): Features {
  const nz = (v: number | null) => (v === null || v === 0 ? NaN : v); // Python の `x or NAN` と同じ
  const f: Features = {
    surface: race.surface,
    distance: race.distance ?? NaN,
    going: race.going ?? NaN,
    field_size: race.fieldSize,
    venue: race.venue,
    prize_1st: race.prize1stMan ?? NaN,
    waku: nz(runner.waku), umaban: nz(runner.umaban), weight: nz(runner.weight), age: nz(runner.age),
    sex: runner.sex !== null && runner.sex in SEX ? SEX[runner.sex] : NaN,
    body_weight: nz(runner.bodyWeight),
    body_weight_diff: runner.bodyWeightDiff ?? NaN,
    train_rank: nz(runner.trainRank ?? null),
  };
  for (const k of PEDIGREE_KEYS) f[k] = runner.pedigree?.[k] ?? NaN;
  f.umaban_ratio = Number.isNaN(f.umaban) ? NaN : f.umaban / race.fieldSize;
  Object.assign(f, horseFeatures(store, race, runner.horse, runner.extraRuns));
  Object.assign(f, c4Features(store, race, horseRuns(store, runner.horse, runner.extraRuns).filter((r) => r[0] < race.date)));
  Object.assign(f, rlFeatures(race, horseRuns(store, runner.horse, runner.extraRuns).filter((r) => r[0] < race.date)));
  Object.assign(f, critPopFeatures(store, race, runner, horseRuns(store, runner.horse, runner.extraRuns).filter((r) => r[0] < race.date)));
  if (runner.rlAfterOverride) Object.assign(f, runner.rlAfterOverride);
  const rt = store.ratings?.[runner.horse];
  f.elom = rt?.[0] ?? 1500; f.elom_n = rt?.[1] ?? 0;
  f.elos = rt?.[race.surface === 0 ? 2 : 4] ?? 1500; f.elos_n = rt?.[race.surface === 0 ? 3 : 5] ?? 0;
  // 外国馬で JRA の走がない（レーティングがない）：海外の走から見積もった能力指数から初めの値（features.py の foreign_rating）
  const ri = store.ratingInit?.[String(race.surface)];
  if (runner.foreign && !rt && ri && !Number.isNaN(f.ab_wmean)) {
    f.elom = ri.elom[0] + ri.elom[1] * f.ab_wmean;
    f.elos = ri.elos[0] + ri.elos[1] * f.ab_wmean;
    f._est_rating = 1;
  }
  if (runner.foreign && runner.wbrr) {
    f.elom = runner.wbrr.elom;
    f.elos = runner.wbrr.elos[race.surface === 0 ? 0 : 1];
    f._est_rating = 2;
  }
  const tr = trainerStats(store, race, runner.trainerKey);
  Object.assign(f, {
    trainer_n: tr.n, trainer_top3: rate(tr.top3, tr.n), trainer_venue_n: tr.venueN, trainer_venue_top3: rate(tr.venueTop3, tr.venueN),
    trainer_n_py: tr.pyN, trainer_top3_py: rate(tr.pyTop3, tr.pyN),
  });
  // 馬主・生産牧場の今年・前年（store の people。最終日より後の分はない）
  const y = race.date.slice(0, 4);
  for (const kind of ["owner", "breeder"] as const) {
    const name = normOwner(runner[kind]);
    for (const [suf, yr] of [["y", y], ["py", String(Number(y) - 1)]] as const) {
      let n = 0;
      let t = 0;
      for (const d of (name ? store.people?.[kind]?.[name] : undefined) ?? []) {
        if (d[0] < race.date && d[0].slice(0, 4) === yr) { n += d[1]; t += d[2]; }
      }
      f[`${kind}_n_${suf}`] = n;
      f[`${kind}_top3_${suf}`] = rate(t, n);
    }
  }
  const wc = wakuCourse(store, race, runner.waku);
  f.waku_course_n = wc.n;
  f.waku_course_diff = wc.diff;
  const prior = horseRuns(store, runner.horse, runner.extraRuns).filter((r) => r[0] < race.date);
  const last = prior.length ? prior[prior.length - 1] : null;
  f.weight_change = last && runner.weight && last[12] ? runner.weight - last[12] : NaN;
  const lastJockey = last ? store.names?.[last[13]] ?? "" : "";
  f.jockey_change = last && runner.jockeyKey && lastJockey ? (runner.jockeyKey === lastJockey ? 0 : 1) : NaN;
  const j = jockeyStats(store, race, runner.jockeyKey);
  Object.assign(f, {
    jockey_n: j.n, jockey_top3: rate(j.top3, j.n),
    jockey_venue_n: j.venueN, jockey_venue_top3: rate(j.venueTop3, j.venueN),
    jockey_course_n: j.courseN, jockey_course_top3: rate(j.courseTop3, j.courseN),
    jockey_n_py: j.pyN, jockey_top3_py: rate(j.pyTop3, j.pyN),
  });
  if (runner.foreign) {
    // 外国馬：短期免許の騎手は今年のかわりに JRA での通算（features.py の jockey_career_features）。JRA での騎乗がなければ後で中央値（fillForeignPeople）
    const career = (runner.jockeyKey ? store.jockeyCareer?.[runner.jockeyKey] ?? [] : []).filter((r) => r[0] < race.date);
    if (career.length) {
      const cnt = (cond: (r: (typeof career)[number]) => boolean) => { const sel = career.filter(cond); return [sel.length, sel.reduce((a, r) => a + r[4], 0)]; };
      const [n, t] = cnt(() => true);
      const [vn, vt] = cnt((r) => r[1] === race.venue);
      const [cn, ct] = cnt((r) => r[1] === race.venue && r[2] === race.surface && r[3] === race.distance);
      Object.assign(f, { jockey_n: n, jockey_top3: rate(t, n), jockey_venue_n: vn, jockey_venue_top3: rate(vt, vn), jockey_course_n: cn, jockey_course_top3: rate(ct, cn) });
      f._est_jockey_career = 1;
    } else if (!(runner.jockeyKey ? store.jockeys[runner.jockeyKey] ?? [] : []).some((r) => r[0] < race.date)) {
      f._jockey_missing = 1;
    }
  }
  jockeyDir(store, race, f, lastJockey, runner.jockeyKey);
  Object.assign(f, jk3Features(store, race, runner.jockeyKey));
  Object.assign(f, runner.lineOverride ?? lineFeatures(store, race, runner.sireId ?? null, runner.bmsId ?? null));
  // 馬場の細かい値（features.py の baba_features）
  const b = race.baba;
  const turf = race.surface === 0;
  const moist = b?.moist ?? null;
  const mean = store.babaMean?.[`${race.venue}-${race.surface}`]?.[race.date.slice(0, 4)];
  f.baba_cushion = turf && b?.cushion != null ? b.cushion : NaN;
  f.baba_moist = moist ?? NaN;
  f.baba_moist_rel = moist != null && mean != null ? moist - mean : NaN;
  f.course_letter = turf && b?.course != null ? b.course : NaN;
  return f;
}

const JL_K = 30; // features.py の JL_K
export const JK3_FEATURES = ["jk3_course_n", "jk3_course_top3", "jk3_course_aff", "jk3_venue_n", "jk3_venue_top3", "jk3_venue_aff"];
export const LINE_FEATURES = ["bff_f_str", "bff_f_course_aff", "bff_f_venue_aff", "bff_f_course_n", "bff_mf_str", "bff_mf_course_aff", "bff_mf_venue_aff"];
const pyStr = (v: number | null | undefined) => (v === null || v === undefined ? "None" : String(v)); // Python の str()（距離は整数）

/** 騎手の直近3年のコース実績（features.py の add_jk3_features と同じ）. */
export function jk3Features(store: Store, race: RaceInput, jockeyKey: string | null): Features {
  const f: Features = {};
  if (!jockeyKey) { for (const k of JK3_FEATURES) f[k] = NaN; return f; }
  const hi = race.date;
  const lo = `${String(Number(hi.slice(0, 4)) - 3).padStart(4, "0")}${hi.slice(4)}`;
  const glob = (key: string): [number, number] => {
    let n = 0;
    let t = 0;
    for (const e of store.jk3Global?.[key] ?? []) if (e[0] >= lo && e[0] < hi) { n += e[1]; t += e[2]; }
    return [n, t];
  };
  const rides = (store.jockeys[jockeyKey] ?? []).filter((r) => r[0] >= lo && r[0] < hi);
  const own = (cond: (r: (typeof rides)[number]) => boolean): [number, number] => {
    let n = 0;
    let t = 0;
    for (const r of rides) if (cond(r)) { n += 1; t += r[4]; }
    return [n, t];
  };
  const [gn, gt] = glob("all");
  const g = gn ? gt / gn : NaN;
  const [jn, jt] = own(() => true);
  const j = (jt + JL_K * g) / (jn + JL_K);
  const levels: [string, string, (r: (typeof rides)[number]) => boolean][] = [
    ["course", `c|${race.venue}|${race.surface}|${pyStr(race.distance)}`, (r) => r[1] === race.venue && r[2] === race.surface && r[3] === race.distance],
    ["venue", `v|${race.venue}|${race.surface}`, (r) => r[1] === race.venue && r[2] === race.surface],
  ];
  for (const [tag, key, cond] of levels) {
    const [cn, ct] = glob(key);
    const c = (ct + JL_K * g) / (cn + JL_K);
    const exp = (j * c) / g;
    const [n, t] = own(cond);
    const sv = (t + JL_K * exp) / (n + JL_K);
    f[`jk3_${tag}_n`] = n;
    f[`jk3_${tag}_top3`] = sv;
    f[`jk3_${tag}_aff`] = exp > 0 ? sv / exp : NaN;
  }
  return f;
}

/** 系統（父の父）×コース（features.py の add_line_features・line_values と同じ）。store の最終日より後のレースは最終日の分も足す. */
export function lineFeatures(store: Store, race: RaceInput, sireId: string | null, bmsId: string | null): Features {
  const f: Features = {};
  for (const k of LINE_FEATURES) f[k] = NaN;
  const L = store.line;
  if (!L) return f;
  const withLast = race.date > L.lastDate;
  const get = (k: string): [number, number] => {
    const b = L.base[k];
    const l = withLast ? L.last[k] : undefined;
    return [(b?.[0] ?? 0) + (l?.[0] ?? 0), (b?.[1] ?? 0) + (l?.[1] ?? 0)];
  };
  const key = (side: string, g: string, parts: (number | string)[]) => [side, g, ...parts.map(String)].join("|");
  const sk = ["s", race.surface];
  const ck = ["c", race.venue, race.surface, pyStr(race.distance)];
  const vk = ["v", race.venue, race.surface];
  const sa = get(key("ALL", "", sk));
  if (!sa[0]) return f;
  const sAll = sa[1] / sa[0];
  const ca = get(key("ALL", "", ck));
  const va = get(key("ALL", "", vk));
  const cAll = (ca[1] + JL_K * sAll) / (ca[0] + JL_K);
  const vAll = (va[1] + JL_K * sAll) / (va[0] + JL_K);
  for (const [side, sid] of [["f", sireId], ["mf", bmsId]] as const) {
    const gname = sid ? L.father[sid] : undefined;
    if (!gname) continue;
    const gs = get(key(side, gname, sk));
    const sG = (gs[1] + JL_K * sAll) / (gs[0] + JL_K);
    const st = sG / sAll;
    f[`bff_${side}_str`] = st;
    for (const [lv, k, base] of [["course", ck, cAll], ["venue", vk, vAll]] as const) {
      const e = get(key(side, gname, k));
      const exp = st * base;
      f[`bff_${side}_${lv}_aff`] = ((e[1] + JL_K * exp) / (e[0] + JL_K)) / exp;
      if (side === "f" && lv === "course") f.bff_f_course_n = e[0];
    }
  }
  return f;
}

/** 乗り替わりの向き（features.py の jockey_dir_features）：前走の騎手の3着内率（前の年・今年）と、今回の騎手との差. */
function jockeyDir(store: Store, race: RaceInput, f: Features, lastJockey: string, jockeyKey: string | null): void {
  if (lastJockey && jockeyKey) {
    const pj = jockeyStats(store, race, lastJockey);
    const pPy = rate(pj.pyTop3, pj.pyN);
    const pTy = rate(pj.top3, pj.n);
    const same = jockeyKey === lastJockey;
    f.jc_prev_top3_py = pPy;
    f.jc_delta_py = same ? 0 : f.jockey_top3_py - pPy;
    f.jc_delta_ty = same ? 0 : f.jockey_top3 - pTy;
  } else {
    f.jc_prev_top3_py = NaN; f.jc_delta_py = NaN; f.jc_delta_ty = NaN;
  }
}

const TRAINER_FILL = ["trainer_n", "trainer_top3", "trainer_venue_n", "trainer_venue_top3", "trainer_n_py", "trainer_top3_py"];
const OWNER_FILL = ["owner", "breeder"].flatMap((k) => ["y", "py"].flatMap((y) => [`${k}_n_${y}`, `${k}_top3_${y}`]));
const JOCKEY_FILL = ["jockey_n", "jockey_top3", "jockey_venue_n", "jockey_venue_top3", "jockey_course_n", "jockey_course_top3", "jockey_n_py", "jockey_top3_py"];

const LEVEL_FILL = ["lv_field_form", "lv_field_tidx", "lv_after_n", "lv_after_top3", "lv_beaten_form", "lv_lost_form"];
/** 外国馬の能力指数が、同じレースの日本馬の中で下から何割か（features.py の strength_q）. */
function strengthQ(rows: Features[], runners: RunnerInput[], f: Features): number {
  const a = f.ab_wmean;
  const xs = rows.filter((x, i) => !runners[i].foreign && !Number.isNaN(x.ab_wmean)).map((x) => x.ab_wmean);
  if (Number.isNaN(a) || !xs.length) return 0.5;
  let below = 0;
  for (const x of xs) below += x < a ? 1 : x === a ? 0.5 : 0;
  return below / xs.length;
}
/** 小さい順に並べた割合 q の位置の値（features.py の quantile_of）. */
function quantileOf(vals: number[], q: number): number {
  const xs = vals.filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);
  if (!xs.length) return NaN;
  const pos = q * (xs.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, xs.length - 1);
  return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo);
}

/**
 * 外国馬の調教師・馬主・生産者（と、JRA での騎乗がない騎手）の成績を、同じレースの日本馬の、その外国馬の強さの位置の値で埋める
 * （features.py の fill_foreign_people。2026-11-26 に中央値から変えた）。runnerFeatures のあと、addFormDeviation などの前に呼ぶ。
 * 埋めた項目の名前を馬ごとに返す（画面の「推定」用）
 */
export function fillForeignPeople(store: Store, race: RaceInput, rows: Features[], runners: RunnerInput[]): string[][] {
  const est = rows.map((f) => [...(f._est_rating ? ["elom", "elos"] : []), ...(f._est_rating === 2 ? ["wbrr"] : []), ...(f._est_jockey_career ? ["jockey_career"] : [])]);
  const japanese = rows.filter((_, i) => !runners[i].foreign);
  if (!japanese.length || !runners.some((r) => r.foreign)) return est;
  const qs = rows.map((f, i) => (runners[i].foreign ? strengthQ(rows, runners, f) : 0.5));
  const jtop = japanese.map((x) => x.jockey_top3).filter((v) => !Number.isNaN(v));
  rows.forEach((f, i) => {
    const r = runners[i];
    if (!r.foreign) return;
    const keys = [...TRAINER_FILL, ...OWNER_FILL, ...(f._jockey_missing ? JOCKEY_FILL : [])];
    // JRA で乗ったことがない騎手は中央値。JRA-VAN Ver.World に載っていれば、式で出した3着内率の日本馬の騎手の中での位置（features.py と同じ）
    const tg = f._jockey_missing ? r.jockeyWorldTarget ?? null : null;
    let jq = 0.5;
    if (tg !== null && jtop.length) {
      let below = 0;
      for (const x of jtop) below += x < tg ? 1 : x === tg ? 0.5 : 0;
      jq = below / jtop.length;
    }
    if (tg !== null) est[i].push("jockey_world");
    for (const k of keys) f[k] = quantileOf(japanese.map((x) => x[k]), JOCKEY_FILL.includes(k) ? jq : qs[i]);
    f._q = qs[i];
    est[i].push(...keys);
    const prior = horseRuns(store, r.horse, r.extraRuns).filter((x) => x[0] < race.date);
    const last = prior.length ? prior[prior.length - 1] : null;
    jockeyDir(store, race, f, last ? store.names?.[last[13]] ?? "" : "", r.jockeyKey);
  });
  return est;
}

/** 外国馬の前走レベル（海外の走は相手の成績がないので欠ける）を、同じレースの日本馬の、強さの位置の値で埋める
 * （features.py の fill_foreign_level）。addOpponentFeatures のあとに呼ぶ。埋めた項目の名前を返す. */
export function fillForeignLevel(rows: Features[], runners: RunnerInput[]): string[][] {
  const japanese = rows.filter((_, i) => !runners[i].foreign);
  return rows.map((f, i) => {
    if (!runners[i].foreign || !japanese.length) return [];
    const keys = LEVEL_FILL.filter((k) => Number.isNaN(f[k]));
    for (const k of keys) f[k] = quantileOf(japanese.map((x) => x[k]), f._q ?? 0.5);
    return keys;
  });
}

/** レーティングの、出走馬の中での順位÷頭数・偏差・最高との差（scripts/ml/features.py の add_rating_field と同じ。足す前に小さい順に並べる）. */
// 調教の短評・過去走の人気（2026-12-07。scripts/ml/features.py の CRIT_POP_FEATURES・crit_rate_of・crit_pop_features・add_crit_field と同じ）
const CRIT_K = 50;
const CRIT_PRIOR0 = 0.3;

/** 短評ごとの [出走数, 3着以内] と全体の合計（レースの日より前。store の critic の base＋days）. */
function criticStats(store: Store, critic: string | null, date: string): { n: number; t: number; allN: number; allT: number } {
  const c = store.critic;
  let n = 0, t = 0, allN = 0, allT = 0;
  if (!c) return { n, t, allN, allT };
  const words = new Set([...Object.keys(c.base), ...Object.keys(c.days)]);
  for (const w of words) {
    const b = c.base[w];
    let wn = b ? b[0] : 0;
    let wt = b ? b[1] : 0;
    for (const d of c.days[w] ?? []) if (d[0] < date) { wn += d[1]; wt += d[2]; }
    allN += wn; allT += wt;
    if (w === critic) { n = wn; t = wt; }
  }
  return { n, t, allN, allT };
}

function critPopFeatures(store: Store, race: RaceInput, runner: RunnerInput, runs: Store["horses"][string]): Features {
  const f: Features = {};
  const critic = runner.critic || null;
  if (critic) {
    const s = criticStats(store, critic, race.date);
    const prior = s.allN ? s.allT / s.allN : CRIT_PRIOR0;
    f.crit_rate = (s.t + CRIT_K * prior) / (s.n + CRIT_K);
    f.crit_n = s.n;
  } else { f.crit_rate = NaN; f.crit_n = NaN; }
  const last = runs.length ? runs[runs.length - 1] : null;
  const v = (r: (typeof runs)[number] | null, i: number): number | null => (r ? (r[i] as number | null | undefined) ?? null : null);
  const lc = v(last, 39);
  f.crit_prev_diff = lc !== null && !Number.isNaN(f.crit_rate) ? f.crit_rate - lc : NaN;
  const tr = runner.trainRank ?? null;
  const ltr = v(last, 40);
  f.trank_prev_diff = tr && ltr ? tr - ltr : NaN;
  const fin = (r: (typeof runs)[number]) => (r[6] >= 0 ? r[6] : null); // -1＝中止（Python の None）
  const pl = v(last, 36);
  f.pop_last1 = last && pl && last[5] ? pl / last[5] : NaN;
  const mk = v(last, 37);
  f.mktp_last1 = mk ?? NaN;
  const lo = v(last, 38);
  f.lodds_last1 = lo ?? NaN;
  const r5 = runs.slice(-5);
  let ps = 0, pn = 0, bs = 0, bn = 0, ff = 0;
  for (const r of r5) {
    const p = v(r, 36);
    if (p && r[5]) {
      ps += p / r[5]; pn++;
      const fi = fin(r);
      if (fi !== null) { bs += (p - fi) / r[5]; bn++; }
    }
    if (p && p <= 3 && !(fin(r) !== null && fin(r)! <= 3)) ff++;
  }
  f.pop_mean5 = pn ? ps / pn : NaN;
  f.beat_last1 = last && pl && last[5] && fin(last) !== null ? (pl - fin(last)!) / last[5] : NaN;
  f.beat_mean5 = bn ? bs / bn : NaN;
  f.favfail_n5 = runs.length ? ff : NaN;
  return f;
}

/** 出走馬の中の短評の率の差（平均との差）・順位（自分より高い馬の数＋1）÷頭数. features.py の add_crit_field と同じ. */
export function addCritField(rows: Features[]): void {
  const ok = rows.map((r) => r.crit_rate).filter((x) => !Number.isNaN(x));
  let s = 0;
  for (const x of ok) s += x;
  const m = ok.length ? s / ok.length : NaN;
  for (const r of rows) {
    const x = r.crit_rate;
    r.crit_rel = Number.isNaN(x) ? NaN : x - m;
    r.crit_rank = Number.isNaN(x) ? NaN : (ok.filter((y) => y > x).length + 1) / rows.length;
  }
}

// 出走レースレベル（2026-12-02。scripts/ml/features.py の RL_FEATURES・rl_features・add_rl_field と同じ）
const RL_RUNS = 20;
const RL_TAU = 365 / Math.LN2; // 重み exp(−日数 ÷ RL_TAU)＝1年で半分
const FORM_RUNS_RL = 5;
/** runs は今回より前の走（古い順）。rl_after_* は store に入れた「最終日までの数」を足す（最終日より後のレースで Python と同じ値）. */
function rlFeatures(race: RaceInput, runs: Store["horses"][string]): Features {
  const f: Features = {};
  const sel = runs.slice(-RL_RUNS);
  ([["rl_elo", 30], ["rl_elo3", 31], ["rl_ab", 32], ["rl_ab3", 33]] as const).forEach(([key, idx]) => {
    let s = 0;
    let ws = 0;
    for (const x of sel) {
      const v = x[idx];
      if (v === null || v === undefined) continue;
      const w = Math.exp(-daysBetween(x[0], race.date) / RL_TAU);
      s += w * v;
      ws += w;
    }
    f[key + "_wall"] = ws ? s / ws : NaN;
  });
  let n = 0;
  let t = 0;
  for (const x of runs.slice(-FORM_RUNS_RL)) {
    if (x[24] === null || x[24] === undefined || x[34] === null || x[34] === undefined) continue;
    n += x[34];
    t += x[35] ?? 0;
  }
  f.rl_after_n5 = n;
  f.rl_after_top3_5 = n ? t / n : NaN;
  return f;
}
const RANK_EPS = 1e-9;
function addRlField(rows: Features[]): void {
  for (const key of ["rl_elo_wall", "rl_ab_wall"]) {
    const vals = rows.map((r) => r[key]).filter((v) => !Number.isNaN(v)).sort((a, b) => a - b);
    if (!vals.length) {
      for (const r of rows) { r[key + "_rank"] = NaN; r[key + "_z"] = NaN; }
      continue;
    }
    let sum = 0;
    for (const v of vals) sum += v;
    const m = sum / vals.length;
    const sq = vals.map((v) => (v - m) * (v - m)).sort((a, b) => a - b);
    let ss = 0;
    for (const v of sq) ss += v;
    const sd = Math.sqrt(ss / vals.length);
    for (const r of rows) {
      const v = r[key];
      if (Number.isNaN(v)) { r[key + "_rank"] = NaN; r[key + "_z"] = NaN; continue; }
      // 1e-9 より小さい差は同じ値とみなす（features.py の RANK_EPS と同じ。exp の最後の桁が JS と Python で違うため）
      r[key + "_rank"] = (1 + vals.filter((o) => o > v + RANK_EPS).length) / rows.length;
      r[key + "_z"] = sd > 0 ? (v - m) / sd : 0;
    }
  }
}

function addRatingField(rows: Features[]): void {
  for (const name of ["elom", "elos"]) {
    const vals = rows.map((r) => r[name]).sort((a, b) => a - b);
    let sum = 0;
    for (const v of vals) sum += v;
    const m = sum / vals.length;
    const sq = vals.map((v) => (v - m) * (v - m)).sort((a, b) => a - b);
    let ss = 0;
    for (const v of sq) ss += v;
    const sd = Math.sqrt(ss / vals.length);
    const top = vals[vals.length - 1];
    for (const r of rows) {
      const v = r[name];
      r[name + "_rank"] = (1 + vals.filter((o) => o > v).length) / rows.length;
      r[name + "_z"] = sd > 0 ? (v - m) / sd : 0;
      r[name + "_dmax"] = v - top;
    }
  }
}

/** 出走馬全体の先行力（逃げ候補・先行馬の頭数）と、その中での位置取りの順位. */
export function addFieldFeatures(rows: Features[]): void {
  addRatingField(rows);
  addRlField(rows);
  const nige = rows.filter((r) => !Number.isNaN(r.nige_rate) && r.nige_rate >= NIGE_CAND_RATE).length;
  const front = rows.filter((r) => !Number.isNaN(r.pos_first_mean) && r.pos_first_mean <= FRONT_RATIO).length;
  const known = rows.map((r) => r.pos_first_mean).filter((v) => !Number.isNaN(v));
  for (const r of rows) {
    r.field_nige_cands = nige;
    r.field_front = front;
    r.field_front_ratio = front / rows.length;
    const v = r.pos_first_mean;
    r.rel_pos_rank = Number.isNaN(v) ? NaN : (1 + known.filter((x) => x < v).length) / rows.length;
  }
  // 今回の出走馬の中での比較（タイム指数・クラスの、出走馬平均との差と順位÷頭数、出走馬全体の調子）
  for (const key of ["tidx_mean5", "tidx_best5", "prize_ratio_mean5"]) {
    const vals = rows.map((r) => r[key]).filter((x) => !Number.isNaN(x));
    let sum = 0;
    for (const x of vals) sum += x;
    const m = vals.length ? sum / vals.length : NaN;
    for (const r of rows) {
      const x = r[key];
      r["rel_" + key] = Number.isNaN(x) ? NaN : x - m;
      r["rank_" + key] = Number.isNaN(x) ? NaN : (1 + vals.filter((y) => y > x).length) / rows.length;
    }
  }
  const forms = rows.map((r) => r.form_raw).filter((x) => !Number.isNaN(x));
  let formSum = 0;
  for (const x of forms) formSum += x;
  for (const r of rows) r.field_form_mean = forms.length ? formSum / forms.length : NaN;
  // 能力指数・推定上がりの、出走馬の中での比較
  addRelative(rows, "ab_wmean", true);
  addRelative(rows, "ab_best", false);
  addRelative(rows, "ag_dev_wmean", true);
  addTopGap(rows, "ab_wmean", false);
  addTopGap(rows, "abd_w", true);
  addTopGap(rows, "abn_w", true);
  addTopGap(rows, "cond_ab", true);
  // 調教評価の、出走馬の平均との差と、自分より評価が高い馬の数÷頭数
  const ranks = rows.map((r) => r.train_rank).filter((x) => !Number.isNaN(x));
  let rankSum = 0;
  for (const x of ranks) rankSum += x;
  const mr = ranks.length ? rankSum / ranks.length : NaN;
  for (const r of rows) {
    const v = r.train_rank;
    r.train_rank_rel = Number.isNaN(v) ? NaN : v - mr;
    r.train_rank_pos = Number.isNaN(v) ? NaN : ranks.filter((x) => x > v).length / rows.length;
  }
}

/** 想定ペース（表示用）。モデルには頭数・割合の数値を入れている. */
export function expectedPace(nigeCands: number, frontRatio: number): "ハイ" | "ミドル" | "スロー" {
  if (nigeCands >= 2 || frontRatio >= 0.4) return "ハイ";
  if (nigeCands === 0 && frontRatio < 0.25) return "スロー";
  return "ミドル";
}

/** 脚質（表示用）. */
export function runningStyle(f: Features): string | null {
  if (Number.isNaN(f.pos_first_mean)) return null;
  if (f.nige_rate >= NIGE_CAND_RATE) return "逃げ";
  if (f.pos_first_mean <= FRONT_RATIO) return "先行";
  if (f.pos_first_mean <= 2 / 3) return "差し";
  return "追込";
}

/** 同じレースの出走馬の中で form_raw を偏差値化（平均50・標準偏差10, 母標準偏差）. */
export function addFormDeviation(rows: Features[]): void {
  const vals = rows.map((r) => r.form_raw).filter((v) => !Number.isNaN(v));
  if (vals.length < 2) {
    for (const r of rows) r.form_dev = Number.isNaN(r.form_raw) ? NaN : 50;
    return;
  }
  let sum = 0;
  for (const v of vals) sum += v;
  const mean = sum / vals.length;
  let sq = 0;
  for (const v of vals) sq += (v - mean) * (v - mean);
  const sd = Math.sqrt(sq / vals.length);
  for (const r of rows) {
    const v = r.form_raw;
    r.form_dev = Number.isNaN(v) ? NaN : sd === 0 ? 50 : 50 + 10 * (v - mean) / sd;
  }
}
