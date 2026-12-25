// 調教タイム（netkeiba の会員向けの調教ページ）の読み取りと特徴量。
// 読み取りは scripts/ml/collect_training_times.py の parse、計算は scripts/ml/training_feats.py と同じ定義（一致テスト scripts/ml/parity_training.ts）

export type TrainingSession = {
  date: string; course: string; baba: string; rider: string;
  times: (number | null)[]; laps: (number | null)[]; colors: number[];
  awase: string | null; pos: string | null; load: string | null; critic: string | null; rank: string | null;
};
export type TrainingHorse = { umaban: number; horse_id: string | null; horse: string | null; review: string | null; cancel?: boolean; sessions: TrainingSession[] };
// stats：くくり → [本数, 和, 2乗の和]、past：馬の ID → 過去のレースの [最終追切, 本数]（古い順。5走まで）
export type TrainingState = { stats: Record<string, [number, number, number]>; past: Record<string, [number, number][]> };

const MAX_DAYS = 60;
const MIN_N = 200;
const PAST_N = 5;
const REL = ["tt_fin_z", "tt_fin_adj", "tt_fin_1f", "tt_best_adj"];
export const TT_FEATURES = [
  "tt_fin_z", "tt_fin_adj", "tt_fin_1f", "tt_fin_accel", "tt_fin_load", "tt_fin_slope", "tt_fin_wood", "tt_fin_days",
  "tt_fin_jockey", "tt_fin_awase", "tt_fin_awase_load", "tt_best_adj", "tt_mean_adj", "tt_trend", "tt_n", "tt_n14",
  "tt_hard_n", "tt_fast_n", "tt_awase_n", "tt_awase_win", "tt_fin_vs_last", "tt_fin_vs_mean5", "tt_n_vs_last",
  ...REL.flatMap((c) => [`${c}_rel`, `${c}_rank`]),
];
/** 厩舎コメントの評価の印（計算は comment.ts） */
export const CM_FEATURES = ["cm_mark_rate", "cm_mark_rel", "cm_mark_rank", "cm_mark_prev_diff"];
/** 会員向けの中身から作った列（平文でコミットしない。data/ml/pre のモデルには入れない） */
export const MEMBER_FEATURES = [...TT_FEATURES, ...CM_FEATURES];
const LOAD: Record<string, number> = { 馬也: 0, 仕掛: 1, 強め: 1, Ｇ強: 1, 直強: 1, 一杯: 2, Ｇ一: 2, 直一: 2 };

// ---- 読み取り ----
const decode = (s: string) => s.replace(/&amp;/g, "&").replace(/&nbsp;/g, " ").replace(/&lt;/g, "<").replace(/&gt;/g, ">");
const text = (html: string) => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();

function parseSession(row: string): TrainingSession {
  const all = [...row.matchAll(/<td([^>]*)>([\s\S]*?)<\/td>/g)];
  const tds = all.slice(all.findIndex((m) => m[1].includes("Training_Day"))); // 馬の行に最初の1本が入っていることがある
  const vals = tds.map((m) => text(m[2]));
  const out: TrainingSession = {
    date: vals[0].slice(0, 10).replaceAll("/", "-"), course: vals[1], baba: vals[2], rider: vals[3],
    times: [], laps: [], colors: [], awase: null, pos: null, load: null, critic: null, rank: null,
  };
  for (const m of tds[4][2].matchAll(/<li([^>]*)>([\s\S]*?)<\/li>/g)) {
    const t = m[2].replace(/<span[\s\S]*?<\/span>/g, "").trim();
    const lap = m[2].match(/class="RapTime">\(?([\d.]*)\)?</)?.[1];
    out.times.push(/^\d+(\.\d+)?$/.test(t) ? Number(t) : null);
    out.laps.push(lap ? Number(lap) : null);
    out.colors.push(Number(m[1].match(/TokeiColor0(\d)/)?.[1] ?? 0));
  }
  const aw = tds[4][2].match(/class="Comment_Cell">([\s\S]*?)<\/div>/)?.[1];
  out.awase = aw ? text(aw) || null : null;
  [out.pos, out.load, out.critic, out.rank] = [5, 6, 7, 8].map((i) => vals[i] || null);
  return out;
}

/** 会員として見えているページか（ログインが外れると memberRank が変わる）. */
export const isMemberPage = (html: string) => /'memberRank':\s*'SuperPremium'/.test(html);

/** 調教ページ（type=1）→ 馬ごとの調教。読めない行があれば例外. */
export function parseTrainingTimes(html: string): TrainingHorse[] {
  const horses: TrainingHorse[] = [];
  for (const m of html.matchAll(/<tr class\s*=\s*"OikiriDataHead\d+ HorseList([^"]*)"[^>]*>([\s\S]*?)<\/tr>/g)) {
    const row = m[2];
    const umaban = row.match(/class="Umaban">\s*(\d+)/)?.[1];
    if (umaban) {
      const horse = row.match(/href="https:\/\/db\.netkeiba\.com\/horse\/(\w+)"[^>]*>([^<]+)<\/a>/);
      const review = row.match(/class="TrainingReview_Cell">([\s\S]*?)<\/td>/)?.[1];
      horses.push({ umaban: Number(umaban), horse_id: horse?.[1] ?? null, horse: horse ? decode(horse[2]).trim() : null,
        review: review != null ? text(review) : null, cancel: m[1].includes("Cancel"), sessions: [] });
    }
    if (row.includes('class="Training_Day"')) horses[horses.length - 1].sessions.push(parseSession(row));
  }
  const n = horses.reduce((a, h) => a + h.sessions.length, 0);
  const expected = html.split('class="Training_Day"').length - 1;
  if (n !== expected) throw new Error(`調教の行 ${expected} に対して読めたのは ${n}`);
  return horses;
}

// ---- 特徴量 ----
const addUp = (xs: number[]) => { let t = 0; for (const x of xs) t += x; return t; };
const mean = (v: number[]) => { const ok = v.filter((x) => !Number.isNaN(x)); return ok.length ? addUp(ok) / ok.length : NaN; };

function awase(s: string | null): [number, number] | null {
  const t = (s ?? "").replace(/[０-９]/g, (c) => String.fromCharCode(c.charCodeAt(0) - 0xfee0));
  if (!t) return null;
  const m = t.match(/(?:([0-9]+)秒)?([0-9])?(先着|遅れ)/);
  const load = t.match(/馬也|仕掛|強め|Ｇ強|直強|一杯|Ｇ一|直一/)?.[0];
  let v: number;
  if (t.includes("併入") && (!m || t.indexOf("併入") < m.index!)) v = 0;
  else if (m) {
    v = Number(m[1] ?? 0) + Number(m[2] ?? 0) / 10 || 0.05;
    if (m[3] !== "先着") v = -v;
  } else return null;
  return [v, load ? LOAD[load] : NaN];
}

function values(s: TrainingSession): { all?: [string, number]; f1?: number; accel?: number } {
  const t = s.times, lap = s.laps, n = t.length, l = lap.length;
  const first = t.findIndex((x) => x !== null);
  if (first < 0) return {};
  const out: ReturnType<typeof values> = {};
  if (first < n - 1) out.all = [`all${first}`, t[first]!];
  if (t[n - 1] !== null) out.f1 = t[n - 1]!;
  if (l >= 2 && lap[l - 1] !== null && lap[l - 2] !== null && n >= 3 && t[n - 2] !== null) {
    out.accel = lap[l - 1]! - (lap[l - 2]! > 20 ? lap[l - 2]! / 2 : lap[l - 2]!);
  }
  return out;
}

const statKey = (kind: string, course: string, baba: string | null, load: number | null) => `${kind}|${course}|${baba ?? "-"}|${load ?? "-"}`;

function zScore(state: TrainingState, kind: string, v: number, course: string, baba: string, load: number | null): number {
  const keys = load !== null ? [statKey(kind, course, baba, load), statKey(kind, course, null, load)] : [];
  keys.push(statKey(kind, course, baba, null), statKey(kind, course, null, null));
  for (const k of keys) {
    const st = state.stats[k];
    if (!st || st[0] < MIN_N) continue;
    const m = st[1] / st[0];
    const sd = Math.sqrt(Math.max(st[2] / st[0] - m * m, 1e-9));
    return Math.max(-5, Math.min(5, (m - v) / sd));
  }
  return NaN;
}

/** 1レースの 馬番 → TT_FEATURES の値. */
export function trainingFeatures(state: TrainingState, allHorses: TrainingHorse[], date: string): Map<number, Record<string, number>> {
  const out = new Map<number, Record<string, number>>();
  const horses = allHorses.filter((h) => !h.cancel);
  const onlyFinal = horses.length > 0 && Math.max(...horses.map((h) => h.sessions.length)) <= 1;
  for (const h of horses) {
    const f: Record<string, number> = Object.fromEntries(TT_FEATURES.map((c) => [c, NaN]));
    const ss = h.sessions.flatMap((s) => {
      if (!s.date || !s.course || !s.times.some((x) => x) || s.date >= date) return [];
      const days = Math.round((Date.parse(date) - Date.parse(s.date)) / 86400000);
      if (days > MAX_DAYS) return [];
      const course = s.course.replaceAll("一番時計", "").trim();
      const load = LOAD[s.load ?? ""] ?? null;
      const v = values(s);
      const z = (kind: string, x: number, ld: number | null) => zScore(state, kind, x, course, s.baba, ld);
      return [{ s, days, load, course, aw: awase(s.awase),
        z: v.all ? z(v.all[0], v.all[1], null) : NaN, adj: v.all ? z(v.all[0], v.all[1], load) : NaN,
        f1: v.f1 !== undefined ? z("1f", v.f1, load) : NaN, accel: v.accel !== undefined ? z("accel", v.accel, load) : NaN }];
    });
    if (ss.length) {
      ss.sort((a, b) => a.days - b.days);
      const a = ss[0];
      const adj = ss.map((x) => x.adj).filter((x) => !Number.isNaN(x));
      const aw = ss.flatMap((x) => (x.aw ? [x.aw] : []));
      Object.assign(f, {
        tt_fin_z: a.z, tt_fin_adj: a.adj, tt_fin_1f: a.f1, tt_fin_accel: a.accel, tt_fin_load: a.load ?? NaN,
        tt_fin_slope: Number(a.course.includes("坂")), tt_fin_wood: Number(a.course.includes("Ｗ")), tt_fin_days: a.days,
        tt_fin_jockey: Number((a.s.rider || "助手") !== "助手"), tt_fin_awase: a.aw ? a.aw[0] : NaN,
        tt_fin_awase_load: a.aw && a.load !== null ? a.aw[1] - a.load : NaN,
        tt_best_adj: adj.length ? Math.max(...adj) : NaN, tt_mean_adj: mean(adj), tt_trend: a.adj - mean(ss.slice(1).map((x) => x.adj)),
      });
      if (!onlyFinal) {
        Object.assign(f, {
          tt_n: ss.length, tt_n14: ss.filter((x) => x.days <= 14).length, tt_hard_n: ss.filter((x) => (x.load ?? 0) > 0).length,
          tt_fast_n: ss.filter((x) => x.s.colors.some((c) => c)).length, tt_awase_n: aw.length,
          tt_awase_win: aw.length ? addUp(aw.map((x) => Math.sign(x[0]))) / aw.length : NaN,
        });
      }
      const p = h.horse_id ? state.past[h.horse_id] : undefined;
      if (p?.length) {
        const last = p[p.length - 1];
        f.tt_fin_vs_last = a.adj - last[0];
        f.tt_fin_vs_mean5 = a.adj - mean(p.slice(-PAST_N).map((x) => x[0]));
        if (!onlyFinal && last[1]) f.tt_n_vs_last = ss.length - last[1];
      }
    }
    out.set(h.umaban, f);
  }
  const rows = [...out.values()];
  for (const c of REL) {
    const ok = rows.map((f) => f[c]).filter((x) => !Number.isNaN(x));
    const m = mean([...ok].sort((a, b) => a - b));
    for (const f of rows) {
      const v = f[c];
      f[`${c}_rel`] = v - m;
      f[`${c}_rank`] = Number.isNaN(v) ? NaN : (ok.filter((x) => x > v).length + 1) / ok.length;
    }
  }
  return out;
}
