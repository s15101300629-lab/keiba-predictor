// 観点別の「主な項目」を、短い名前＋出走馬の中の順位（○位/○頭）で出す（2026-12-08、依頼者の指示）。
// 依頼者：「項目名は単語で一言」「上げた・下げたは消す」「秒・3番手との差などは分からない」「順位で表現できるものだけ」。
// ここに載せるのは、値の大小で良し悪しが決まる項目だけ（dir：1＝大きいほど良い、−1＝小さいほど良い）。
// 枠・馬体重・間隔・脚質・走数など、大小で良し悪しが決まらない項目は載せない（主な項目に出さない）。
// 同じ名前の項目（例：タイム指数とその順位・偏差・差）は順位が同じなので、1つだけ出す。

export const RANK_FEATURES: Record<string, [label: string, dir: 1 | -1]> = {};
const set = (label: string, dir: 1 | -1, names: string[]) => { for (const n of names) RANK_FEATURES[n] = [label, dir]; };

// タイム指数（能力指数）
set("タイム指数", 1, ["ab_wmean", "ab_wmean_z", "ab_wmean_dmean", "ab_wmean_dmax", "ab_wmean_d3", "ab_wmean_dtop3"]);
set("タイム指数", -1, ["ab_wmean_rank"]);
set("最高指数", 1, ["ab_best", "ab_best_z", "ab_best_dmean", "ab_best_dmax"]);
set("最高指数", -1, ["ab_best_rank"]);
set("前走指数", 1, ["ab_last", "tidx_last1"]);
set("条件指数", 1, ["cond_ab", "cond_ab_dmax", "cond_ab_d3", "cond_ab_dtop3"]);
set("条件指数", -1, ["cond_ab_rank"]);
set("距離指数", 1, ["abd_w", "abd_w_dmax", "abd_w_d3"]);
set("距離指数", -1, ["abd_w_rank"]);
set("近距離指数", 1, ["abn_w", "abn_w_dmax", "abn_w_d3"]);
set("近距離指数", -1, ["abn_w_rank"]);
set("補正前指数", 1, ["tidx_mean5", "rel_tidx_mean5"]);
set("補正前指数", -1, ["rank_tidx_mean5"]);
set("補正前最高指数", 1, ["tidx_best5", "rel_tidx_best5"]);
set("補正前最高指数", -1, ["rank_tidx_best5"]);
set("似た条件の指数", 1, ["sc_ab_best", "sc_ab_mean", "scp_ab_best"]);
set("強敵相手の指数", 1, ["sc_strong_ab"]);
// 上がり
set("上がり", 1, ["ag_dev_wmean", "ag_dev_wmean_z", "ag_dev_wmean_dmean", "ag_dev_wmean_dmax"]);
set("上がり", -1, ["ag_dev_wmean_rank", "ag_rank_wmean"]);
set("最高の上がり", 1, ["ag_dev_best"]);
set("最高の上がり", -1, ["ag_rank_best"]);
set("末脚", -1, ["fade_wmean", "fade_best"]);
// 調子
set("調子", 1, ["form_raw", "form_dev"]);
set("近走着順", 1, ["form_finish_mean"]);
set("近走着差", 1, ["form_time_mean"]);
set("前走着順", 1, ["last1_finish_c"]);
set("前走着差", 1, ["last1_time_c"]);
set("上昇度", 1, ["g_last2", "g_m3_m10", "g_last_best", "g_up_streak", "ab_trend"]);
set("休み明け", 1, ["g_layoff"]);
set("前走人気", -1, ["pop_last1", "lodds_last1"]);
set("前走人気", 1, ["mktp_last1"]);
set("近走人気", -1, ["pop_mean5"]);
set("人気以上の好走", 1, ["beat_last1", "beat_mean5"]);
set("人気での凡走", -1, ["favfail_n5"]);
// レーティング・相手
set("レーティング", 1, ["elom", "elom_z", "elom_dmax"]);
set("レーティング", -1, ["elom_rank"]);
set("芝ダ別レーティング", 1, ["elos", "elos_z", "elos_dmax"]);
set("芝ダ別レーティング", -1, ["elos_rank"]);
set("相手の強さ", 1, ["rl_elo_wall", "rl_elo3_wall", "rl_elo_wall_z"]);
set("相手の強さ", -1, ["rl_elo_wall_rank"]);
set("相手の指数", 1, ["rl_ab_wall", "rl_ab3_wall", "rl_ab_wall_z"]);
set("相手の指数", -1, ["rl_ab_wall_rank"]);
set("相手のその後", 1, ["rl_after_top3_5", "lv_after_top3"]);
set("前走の相手", 1, ["lv_field_form", "lv_field_tidx"]);
set("負かした相手", 1, ["lv_beaten_form"]);
set("対戦成績", 1, ["h2h_ahead", "h2h_adj", "h2h_margin"]);
// 条件適性
set("芝ダ成績", 1, ["surface_top3"]);
set("距離成績", 1, ["dist_top3"]);
set("競馬場成績", 1, ["venue_top3"]);
set("道悪成績", 1, ["wet_top3"]);
set("似た条件の成績", 1, ["sc_top3", "scp_top3"]);
set("似た条件の着順", 1, ["sc_fin_best"]);
set("強敵相手の好走", 1, ["sc_strong"]);
set("似たコース成績", 1, ["sim_straight_top3", "band_straight_top3", "band_elev_top3", "band_both_top3"]);
set("距離適性", 1, ["fit_dist"]);
set("競馬場適性", 1, ["fit_venue"]);
set("直線適性", 1, ["fit_shape"]);
set("馬場適性", 1, ["fit_going"]);
set("回り適性", 1, ["fit_turn"]);
set("距離変更適性", 1, ["fit_change"]);
set("芝ダ適性", 1, ["fit_surface"]);
// 展開
set("ハイペース適性", 1, ["pace_hi", "hp_top3"]);
set("スロー適性", 1, ["pace_sl", "sp_top3"]);
set("位置取りの有利さ", 1, ["c4_rate", "c4_adv"]);
// 騎手
set("騎手", 1, ["jockey_top3"]);
set("騎手（前年）", 1, ["jockey_top3_py"]);
set("騎手の競馬場成績", 1, ["jockey_venue_top3", "jk3_venue_top3", "jk3_venue_aff"]);
set("騎手のコース成績", 1, ["jockey_course_top3", "jk3_course_top3", "jk3_course_aff"]);
set("乗り替わり", 1, ["jc_delta_py", "jc_delta_ty"]);
// 調教・人
set("調教評価", 1, ["train_rank", "train_rank_rel"]);
set("調教評価", -1, ["train_rank_pos"]);
set("調教評価の変化", 1, ["trank_prev_diff"]);
set("最終追切", 1, ["tt_fin_z", "tt_fin_adj", "tt_fin_z_rel", "tt_fin_adj_rel"]);
set("最終追切", -1, ["tt_fin_z_rank", "tt_fin_adj_rank"]);
set("追切ラスト1F", 1, ["tt_fin_1f", "tt_fin_1f_rel"]);
set("追切ラスト1F", -1, ["tt_fin_1f_rank"]);
set("調教の一番時計", 1, ["tt_best_adj", "tt_best_adj_rel"]);
set("調教の一番時計", -1, ["tt_best_adj_rank"]);
set("追切の前走比", 1, ["tt_fin_vs_last", "tt_fin_vs_mean5"]);
set("調教短評", 1, ["crit_rate", "crit_rel"]);
set("調教短評", -1, ["crit_rank"]);
set("調教短評の変化", 1, ["crit_prev_diff"]);
set("厩舎コメント", 1, ["cm_mark_rate", "cm_mark_rel"]);
set("厩舎コメント", -1, ["cm_mark_rank"]);
set("厩舎コメントの変化", 1, ["cm_mark_prev_diff"]);
set("厩舎", 1, ["trainer_top3"]);
set("厩舎（前年）", 1, ["trainer_top3_py"]);
set("厩舎の競馬場成績", 1, ["trainer_venue_top3"]);
set("馬主", 1, ["owner_top3_y"]);
set("馬主（前年）", 1, ["owner_top3_py"]);
set("生産者", 1, ["breeder_top3_y"]);
set("生産者（前年）", 1, ["breeder_top3_py"]);
// 血統
set("血統", 1, ["ped_top3", "pb_win"]);
set("血統の近年成績", 1, ["pb_recent_top3"]);
set("血統の距離成績", 1, ["pb_band_top3", "ped_dist"]);
set("父の距離成績", 1, ["pb_f_band_top3"]);
set("血統の馬場成績", 1, ["pb_going_top3"]);
set("道悪血統", 1, ["ped_heavy", "ped_wet"]);
set("父系", 1, ["bff_f_str"]);
set("父系のコース相性", 1, ["bff_f_course_aff"]);
set("父系の競馬場相性", 1, ["bff_f_venue_aff"]);
set("母父系", 1, ["bff_mf_str"]);
set("母父系のコース相性", 1, ["bff_mf_course_aff"]);
set("母父系の競馬場相性", 1, ["bff_mf_venue_aff"]);

/**
 * 状態（間隔・前走距離・前走からの変化・馬体斤量年齢）の項目は、大小で良し悪しが決まらないので順位にせず、値をそのまま出す（2026-12-10、依頼者の指示）.
 */
const sgn = (v: number, unit: string) => (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(Math.round(v * 10) / 10) + unit;
export const VALUE_FEATURES: Record<string, [label: string, fmt: (v: number) => string]> = {
  days_since_last: ["間隔", (v) => `${Math.round(v)}日`],
  n_prior: ["出走数", (v) => `${Math.round(v)}戦`],
  dist_change: ["距離", (v) => (v === 0 ? "前走と同じ" : `前走から${sgn(v, "m")}`)],
  weight_change: ["斤量の変化", (v) => (v === 0 ? "前走と同じ" : `前走から${sgn(v, "kg")}`)],
  jockey_change: ["騎手", (v) => (v ? "乗り替わり" : "前走と同じ")],
  last1_victim: ["前走の不利", (v) => (v ? "あり" : "なし")],
  victim_n5: ["近5走の不利", (v) => `${Math.round(v)}回`],
  weight: ["斤量", (v) => `${Math.round(v * 10) / 10}kg`],
  age: ["年齢", (v) => `${Math.round(v)}歳`],
  sex: ["性別", (v) => ["牡", "牝", "セン"][Math.round(v)] ?? String(v)],
  body_weight: ["馬体重", (v) => `${Math.round(v)}kg`],
  body_weight_diff: ["馬体重の増減", (v) => (v === 0 ? "増減なし" : sgn(v, "kg"))],
};

export type RankItem = { label: string; rank?: number; total?: number; text?: string };

/**
 * 1頭の観点の中の項目（点の絶対値が大きい順）から、順位で表せるものを上から3つ（同じ名前は1つ）.
 * values：出走馬全頭の、その項目の値（NaN＝なし）。全馬同じ値の項目は出さない.
 */
export function rankItems(names: string[], valuesOf: (name: string) => number[], self: number, limit = 3): RankItem[] {
  const out: RankItem[] = [];
  const used = new Set<string>();
  for (const name of names) {
    const vf = VALUE_FEATURES[name];
    if (vf) {
      const x = valuesOf(name)[self];
      if (x === undefined || Number.isNaN(x) || used.has(vf[0])) continue;
      out.push({ label: vf[0], text: vf[1](x) });
      used.add(vf[0]);
      if (out.length >= limit) break;
      continue;
    }
    const def = RANK_FEATURES[name];
    if (!def || used.has(def[0])) continue;
    const vals = valuesOf(name);
    const v = vals[self];
    if (v === undefined || Number.isNaN(v)) continue;
    const known = vals.filter((x) => !Number.isNaN(x));
    if (known.length < 2 || known.every((x) => x === known[0])) continue;
    const better = known.filter((x) => (def[1] === 1 ? x > v : x < v)).length;
    out.push({ label: def[0], rank: better + 1, total: known.length });
    used.add(def[0]);
    if (out.length >= limit) break;
  }
  return out;
}

/**
 * 主な項目が1つも出せないときの理由（2026-12-08 の形で、中身が空だと押しても開かなかった。2026-12-10、依頼者の指摘）.
 * この馬の値がない項目の名前・全馬同じ値の項目の名前を返す。順位で表せる項目がそもそもない観点は「順位で表せる項目なし」.
 */
export function emptyReason(names: string[], valuesOf: (name: string) => number[], self: number): string {
  const missing = new Set<string>();
  const same = new Set<string>();
  let any = false;
  for (const name of names) {
    if (VALUE_FEATURES[name] && Number.isNaN(valuesOf(name)[self] ?? Number.NaN)) { any = true; missing.add(VALUE_FEATURES[name][0]); continue; }
    const def = RANK_FEATURES[name];
    if (!def) continue;
    any = true;
    const vals = valuesOf(name);
    if (Number.isNaN(vals[self] ?? Number.NaN)) { missing.add(def[0]); continue; }
    const known = vals.filter((x) => !Number.isNaN(x));
    if (known.length < 2 || known.every((x) => x === known[0])) same.add(def[0]);
  }
  if (!any) return "順位で表せる項目なし";
  for (const l of missing) same.delete(l);
  return [missing.size ? `${[...missing].join("・")}：この馬はデータなし` : null,
    same.size ? `${[...same].join("・")}：全馬同じ` : null].filter(Boolean).join("\n");
}
