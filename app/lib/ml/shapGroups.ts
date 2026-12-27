// AI予想の「各観点」：SHAP の寄与（app/lib/ml/shap.ts）を、モデルの入力のまとまりごとに足す。
// 観点の順位＝出走馬の中で、その観点がAIスコアを押し上げた量の順。モデルに入っていない観点は出さない。

export const SHAP_GROUPS = [
  "タイム指数", "レーティング", "出走レースレベル", "上がり", "展開", "調子", "レース間隔", "前走距離",
  "条件適性", "枠順", "騎手", "調教師", "馬主・生産者", "血統", "調教", "馬体・斤量・年齢", "前走からの変化", "レース条件",
] as const;
export type ShapGroup = (typeof SHAP_GROUPS)[number];

// 2026-11-22 に依頼者と決めた観点（キャプチャの「勝ち馬サーチ」「走行解析」に合わせて細かくした）
const EXACT: Record<string, ShapGroup> = {
  surface: "レース条件", distance: "レース条件", going: "レース条件", field_size: "レース条件", venue: "レース条件",
  c_straight: "レース条件", c_elev: "レース条件", c_lap: "レース条件",
  waku: "枠順", umaban: "枠順", umaban_ratio: "枠順",
  // 出走馬の全員で同じ値（レース全体の条件）。2026-12-03 から能力指数のまとまりに入れる（依頼者）
  prize_1st: "レース条件", field_form_mean: "レース条件",
  // 2026-12-02（依頼者）：出走馬の逃げ候補・先行馬の数は、値は全馬同じだが、その馬の脚質との組み合わせで効く（展開）ので「展開」に入れる
  field_nige_cands: "展開", field_front: "展開", field_front_ratio: "展開",
  weight: "馬体・斤量・年齢", age: "馬体・斤量・年齢", sex: "馬体・斤量・年齢", body_weight: "馬体・斤量・年齢", body_weight_diff: "馬体・斤量・年齢",
  n_prior: "レース間隔", days_since_last: "レース間隔", g_layoff: "レース間隔",
  dist_change: "前走距離", fit_change: "条件適性", fit_change_n: "条件適性", // 距離の延長・短縮の得意さは相性（2026-11-29、依頼者の判断）
  surface_change: "条件適性", weight_change: "前走からの変化", jockey_change: "前走からの変化", // 芝ダ替わりも相性。斤量・不利は状態
  last1_victim: "前走からの変化", victim_n5: "前走からの変化",
  pos_last_mean: "展開", rel_pos_rank: "展開", pos_std: "展開",
};
const PREFIX: [string, ShapGroup][] = [
  ["c4_", "展開"], ["elom", "レーティング"], ["elos", "レーティング"],
  ["cond_ab", "タイム指数"], ["fit_", "条件適性"], ["surface_", "条件適性"], ["dist_", "条件適性"], ["venue_", "条件適性"], ["wet_", "条件適性"],
  ["sim_", "条件適性"], ["band_", "条件適性"], ["sc_ab", "タイム指数"], ["sc_strong_ab", "タイム指数"], ["sc_fin", "条件適性"], ["sc_", "条件適性"], ["scp_ab", "タイム指数"], ["scp_", "条件適性"],
  ["ab_", "タイム指数"], ["tidx_", "タイム指数"], ["rel_tidx", "タイム指数"], ["rank_tidx", "タイム指数"],
  ["ag_", "上がり"], ["early_gap", "上がり"], ["fade_", "上がり"],
  ["form_", "調子"], ["last1_", "調子"], ["g_", "調子"],
  ["pos_", "展開"], ["nige_", "展開"], ["senko_", "展開"], ["hp_", "展開"], ["sp_", "展開"], ["field_", "展開"], ["pace_", "展開"],
  ["prize_ratio", "出走レースレベル"], ["rel_prize", "出走レースレベル"], ["rank_prize", "出走レースレベル"], ["lv_", "出走レースレベル"], ["h2h_", "出走レースレベル"], ["rl_", "出走レースレベル"],
  ["jockey_", "騎手"], ["trainer_", "調教師"], ["owner_", "馬主・生産者"], ["breeder_", "馬主・生産者"], ["ped_", "血統"], ["pb_", "血統"], ["train_rank", "調教"], ["abd_", "タイム指数"], ["abn_", "タイム指数"],
  // 2026-11-29：騎手のコース実績（3年）・系統×コース。乗り替わりの向き（jc_）・馬場（baba_・course_letter）はどの観点にも入っていなかったので足した
  ["jk3_", "騎手"], ["jc_", "騎手"], ["bff_", "血統"], ["baba_", "レース条件"], ["course_letter", "レース条件"],
  // 2026-12-09（依頼者）：調教の短評・調教評価の前走からの変化は「調教」、過去走の人気・オッズは「調子」（12-07 に足した13項目。それまでどの観点にも入っていなかった）
  ["tt_", "調教"], // 調教タイム（2026-12-23）
  ["cm_", "調教"], // 厩舎コメントの評価の印（2026-12-25）
  ["crit_", "調教"], ["trank_prev_diff", "調教"],
  ["pop_", "調子"], ["mktp_", "調子"], ["lodds_", "調子"], ["beat_", "調子"], ["favfail_", "調子"],
];

/**
 * 画面の大きなまとまり（2026-11-29、依頼者の指示）。モデル・SHAP・点の計算は細かい観点（SHAP_GROUPS）のまま。
 * まとまりの点＝中の細かい観点の点の合計。画面には点を出さず、出走馬の中での順位だけ出す（2026-12-03、依頼者の指示）。
 */
// 2026-12-03（依頼者）：レース条件・レーティングは能力指数に入れる。調教を別のまとまりにし、調教師・馬主・生産者もその中に（「人」はなくした）
export const BIG_GROUPS = ["能力指数", "レース相性", "血統", "騎手", "状態", "調教"] as const;
export type BigGroup = (typeof BIG_GROUPS)[number];
export const BIG_GROUP_OF: Record<ShapGroup, BigGroup> = {
  調子: "能力指数", タイム指数: "能力指数", 出走レースレベル: "能力指数", 上がり: "能力指数", レーティング: "能力指数", レース条件: "能力指数",
  // 2026-12-02（依頼者）：脚質・ポジションは「展開」1つに（その馬の脚質・位置取り＋出走馬の逃げ・先行の顔ぶれ＋コースの前残り）
  条件適性: "レース相性", 展開: "レース相性", 枠順: "レース相性",
  血統: "血統",
  騎手: "騎手",
  レース間隔: "状態", 前走距離: "状態", 前走からの変化: "状態", "馬体・斤量・年齢": "状態",
  調教: "調教", 調教師: "調教", "馬主・生産者": "調教",
};
/** まとまりの中の細かい観点（SHAP_GROUPS の並び） */
export const subGroupsOf = (big: BigGroup): ShapGroup[] => SHAP_GROUPS.filter((g) => BIG_GROUP_OF[g] === big);

export function shapGroupOf(feature: string): ShapGroup | null {
  if (EXACT[feature]) return EXACT[feature];
  return PREFIX.find(([p]) => feature.startsWith(p))?.[1] ?? null;
}

// 中身の表示用の、項目の短い名前（ないものは項目名のまま）
const LABELS: Record<string, string> = {
  jk3_course_n: "騎手の同じコースの騎乗数（3年）", jk3_course_top3: "騎手の同じコースの3着内率（3年）", jk3_course_aff: "騎手の同じコースの得意さ（3年）",
  jk3_venue_n: "騎手の同じ競馬場の騎乗数（3年）", jk3_venue_top3: "騎手の同じ競馬場の3着内率（3年）", jk3_venue_aff: "騎手の同じ競馬場の得意さ（3年）",
  bff_f_str: "父系（父の父）の強さ", bff_f_course_aff: "父系のこのコースの得意さ", bff_f_venue_aff: "父系のこの競馬場の得意さ", bff_f_course_n: "父系のこのコースの走数",
  bff_mf_str: "母父系（母父の父）の強さ", bff_mf_course_aff: "母父系のこのコースの得意さ", bff_mf_venue_aff: "母父系のこの競馬場の得意さ",
  ab_wmean: "タイム指数（近走の直近加重平均）", ab_best: "タイム指数（近走の最高）", ab_last: "タイム指数（前走）", ab_trend: "タイム指数の傾き",
  ab_wmean_rank: "タイム指数の出走馬の中の順位", ab_wmean_dmax: "タイム指数の、出走馬の最高との差", ab_wmean_dmean: "タイム指数の、出走馬の平均との差",
  ab_wmean_d3: "タイム指数の、3番手との差", ab_wmean_dtop3: "タイム指数の、上位3頭との差", ab_best_dmax: "最高のタイム指数の、出走馬の最高との差",
  tidx_mean5: "補正前のタイム指数（近5走平均）", tidx_best5: "補正前のタイム指数（近5走最高）", tidx_last1: "補正前のタイム指数（前走）",
  ag_dev_wmean: "推定上がりの速さ（直近加重平均）", ag_dev_best: "推定上がりの速さ（最高）", ag_rank_wmean: "推定上がりの順位",
  form_dev: "調子偏差値", form_raw: "調子（近5走）", form_finish_mean: "近5走の着順", form_time_mean: "近5走の勝ち馬との差",
  last1_finish_c: "前走の着順", last1_time_c: "前走の勝ち馬との差", n_prior: "過去の出走数", days_since_last: "前走からの間隔",
  cond_ab: "今回の条件での能力", cond_ab_rank: "今回の条件での能力の順位", cond_ab_dmax: "今回の条件での能力の、最高との差",
  fit_dist: "距離の得意さ", fit_venue: "競馬場の得意さ", fit_going: "馬場の得意さ", fit_turn: "回りの得意さ", fit_shape: "直線の長さの得意さ",
  surface_top3: "同じ芝ダの3着内率", dist_top3: "近い距離の3着内率", venue_top3: "同じ競馬場の3着内率", wet_top3: "稍重以上の3着内率",
  pos_first_mean: "最初のコーナーの位置", pos_last_mean: "最後のコーナーの位置", nige_rate: "逃げた割合", senko_rate: "先行した割合",
  rel_pos_rank: "出走馬の中の位置取りの順位", field_front_ratio: "先行馬の割合",
  prize_ratio_last: "クラスの上下（前走比）", prize_ratio_mean5: "クラスの上下（近5走比）", rel_prize_ratio_mean5: "クラスの、出走馬平均との差",
  lv_field_form: "前走の相手の調子", lv_field_tidx: "前走の相手の補正前のタイム指数", h2h_ahead: "今回の相手への先着率",
  jockey_top3: "騎手の今年の3着内率", jockey_venue_top3: "騎手の同じ競馬場の3着内率", jockey_course_top3: "騎手の同じコースの3着内率", jockey_top3_py: "騎手の前年の3着内率",
  trainer_top3: "調教師の今年の3着内率", trainer_venue_top3: "調教師の同じ競馬場の3着内率", trainer_top3_py: "調教師の前年の3着内率",
  owner_top3_y: "馬主の今年の3着内率", owner_top3_py: "馬主の前年の3着内率", breeder_top3_y: "生産者の今年の3着内率", breeder_top3_py: "生産者の前年の3着内率",
  abd_w: "タイム指数（今回の距離に近い走ほど重く見た平均）", abd_w_rank: "距離で重み付けしたタイム指数の順位", abd_w_dmax: "距離で重み付けしたタイム指数の、出走馬の最高との差",
  abd_w_d3: "距離で重み付けしたタイム指数の、3番手との差", abn_w: "タイム指数（今回の距離 ±400m の走の平均）", abn_w_rank: "近い距離のタイム指数の順位",
  abn_w_dmax: "近い距離のタイム指数の、出走馬の最高との差", abn_w_d3: "近い距離のタイム指数の、3番手との差",
  pb_band_top3: "血統の今回の芝ダ×距離での3着内率", pb_going_top3: "血統の今回の芝ダ×馬場での3着内率", pb_win: "血統の今回の芝ダでの勝率",
  pb_recent_top3: "血統の直近3年の3着内率", pb_f_band_top3: "父の今回の芝ダ×距離での3着内率",
  ped_top3: "血統の今回の芝ダでの3着内率", ped_dist: "血統の距離の得意さ", ped_heavy: "血統の道悪倍率", ped_wet: "血統の稍重〜不良の倍率",
  train_rank: "調教評価", train_rank_rel: "調教評価の、出走馬平均との差", train_rank_pos: "調教評価の出走馬の中の順位",
  weight: "斤量", age: "年齢", sex: "性別", body_weight: "馬体重", body_weight_diff: "馬体重の増減",
  dist_change: "距離の変化", surface_change: "芝ダ替わり", weight_change: "斤量の変化", jockey_change: "騎手の乗り替わり",
  waku: "枠番", umaban: "馬番", field_size: "頭数", prize_1st: "1着賞金",
  jockey_venue_n: "騎手の同じ競馬場の騎乗数", jockey_course_n: "騎手の同じコースの騎乗数", jockey_n_py: "騎手の前年の騎乗数", hp_n: "ハイペースの出走数", sp_n: "スローペースの出走数",
  trainer_venue_n: "調教師の同じ競馬場の出走数", trainer_n_py: "調教師の前年の出走数", owner_n_py: "馬主の前年の出走数", breeder_n_py: "生産者の前年の出走数",
  fit_shape_n: "直線の得意さの元の走数", fit_going_n: "馬場の得意さの元の走数", fit_turn_n: "回りの得意さの元の走数", fit_change_n: "延長・短縮の得意さの元の走数",
  pace_hi_n: "ハイペースの走数", pace_sl_n: "スローペースの走数", lv_after_n: "前走の相手のその後の出走数", sim_straight_n: "直線の長さが近いコースの出走数",
  band_straight_n: "直線が同じ区分のコースの出走数", band_straight_top3: "直線が同じ区分のコースの3着内率", band_elev_n: "高低差が同じ区分のコースの出走数",
  band_elev_top3: "高低差が同じ区分のコースの3着内率", band_both_n: "直線・高低差が同じ区分のコースの出走数", sc_n: "似た条件の出走数", scp_n: "似た条件（ペースまで）の出走数",
  ab_std: "タイム指数のばらつき", ab_n: "タイム指数のある走の数", ab_wmean_z: "タイム指数の出走馬の中の偏差", ab_wmean_fstd: "出走馬のタイム指数のばらつき",
  ab_best_rank: "最高のタイム指数の順位", ab_best_z: "最高のタイム指数の偏差", ab_best_dmean: "最高のタイム指数の、出走馬の平均との差",
  ab_wmean_top3_gap: "上位3頭の抜け具合", ab_wmean_close: "タイム指数が平均に近い馬の割合",
  rel_tidx_mean5: "補正前のタイム指数の、出走馬平均との差", rank_tidx_mean5: "補正前のタイム指数の順位", rel_tidx_best5: "補正前の最高タイム指数の、出走馬平均との差", rank_tidx_best5: "補正前の最高タイム指数の順位",
  ag_rank_best: "推定上がりの最高の順位", early_gap_wmean: "600m地点の差", early_gap_best: "600m地点の差（最高）", fade_wmean: "先頭のラップとの差", fade_best: "先頭のラップとの差（最高）",
  ag_dev_wmean_rank: "推定上がりの出走馬の中の順位", ag_dev_wmean_z: "推定上がりの偏差", ag_dev_wmean_dmean: "推定上がりの、出走馬平均との差", ag_dev_wmean_dmax: "推定上がりの、最高との差", ag_dev_wmean_fstd: "出走馬の推定上がりのばらつき",
  g_last2: "直近2走の伸び", g_m3_m10: "近3走と近10走の差", g_last_best: "前走と最高の差", g_up_streak: "連続で良くなった数", g_layoff: "休み明けの変化",
  fit_dist_n: "距離の得意さの元の走数", fit_venue_n: "競馬場の得意さの元の走数", fit_change: "距離延長・短縮の得意さ", fit_surface: "芝ダの得意さ",
  cond_ab_d3: "今回の条件での能力の、3番手との差", cond_ab_dtop3: "今回の条件での能力の、上位3頭との差", cond_ab_top3_gap: "今回の条件での上位3頭の抜け具合", cond_ab_close: "今回の条件で能力が平均に近い馬の割合",
  surface_n: "同じ芝ダの出走数", dist_n: "近い距離の出走数", venue_n: "同じ競馬場の出走数", wet_n: "稍重以上の出走数",
  sim_straight_top3: "直線の長さが近いコースの3着内率", band_both_top3: "直線・高低差が同じ区分のコースの3着内率",
  sc_top3: "似た条件（距離・馬場・ペース）の3着内率", sc_ab_best: "似た条件での最高のタイム指数", sc_ab_mean: "似た条件でのタイム指数の平均", sc_fin_best: "似た条件での最高の着順", sc_strong: "似た条件で3着以内のときの相手の調子（最高）", sc_strong_ab: "似た条件で強い相手と走ったときのタイム指数",
  scp_top3: "似た条件（ペースまで）の3着内率", scp_ab_best: "似た条件（ペースまで）での最高のタイム指数",
  hp_top3: "ハイペースでの3着内率", sp_top3: "スローペースでの3着内率", pace_hi: "ハイペースでの能力の差", pace_sl: "スローペースでの能力の差", pos_std: "位置取りのばらつき",
  field_nige_cands: "出走馬の逃げ候補の数", field_front: "出走馬の先行馬の数",
  rank_prize_ratio_mean5: "クラスの上がり幅の順位（1位＝一番の格上挑戦）", field_form_mean: "出走馬全体の調子", lv_after_top3: "前走の相手のその後の3着内率", lv_beaten_form: "前走で先着した相手の調子", lv_lost_form: "前走で先着された相手の調子",
  h2h_n: "今回の相手との対戦数", h2h_adj: "直接対決の見込みとの差", h2h_margin: "直接対決のタイム差",
  jockey_n: "騎手の今年の騎乗数", trainer_n: "調教師の今年の出走数", owner_n_y: "馬主の今年の出走数", breeder_n_y: "生産者の今年の出走数",
  umaban_ratio: "馬番÷頭数", surface: "芝・ダート", distance: "距離", going: "馬場", venue: "競馬場", c_straight: "直線の長さ", c_elev: "高低差", c_lap: "一周の距離",
  last1_victim: "前走で不利を受けた", victim_n5: "近5走で不利を受けた数",
  elom: "レーティング（相手の強さこみ。全体）", elom_n: "レーティングの元のレース数", elom_rank: "レーティングの出走馬の中の順位",
  elom_z: "レーティングの出走馬の中の偏差", elom_dmax: "レーティングの、出走馬の最高との差",
  elos: "レーティング（今回の芝ダ）", elos_n: "芝ダ別レーティングの元のレース数", elos_rank: "芝ダ別レーティングの順位",
  elos_z: "芝ダ別レーティングの偏差", elos_dmax: "芝ダ別レーティングの、最高との差",
  jc_prev_top3_py: "前走の騎手の前年の3着内率", jc_delta_py: "乗り替わりの向き（今回の騎手−前走の騎手、前年の3着内率）", jc_delta_ty: "乗り替わりの向き（今年の3着内率）",
  baba_cushion: "クッション値", baba_moist: "含水率", baba_moist_rel: "含水率（その競馬場のふだんとの差）", course_letter: "使用コース（A〜D）",
  // 2026-12-08：名前がなく英字のまま出ていた項目（出走レースレベル・調教の短評・過去走の人気）
  rl_elo_wall: "これまでの相手のレーティング（平均）", rl_elo3_wall: "これまでの相手の上位3頭のレーティング", rl_elo_wall_rank: "これまでの相手のレーティングの順位",
  rl_elo_wall_z: "これまでの相手のレーティングの偏差", rl_ab_wall: "これまでの相手のタイム指数（平均）", rl_ab3_wall: "これまでの相手の上位3頭のタイム指数",
  rl_ab_wall_rank: "これまでの相手のタイム指数の順位", rl_ab_wall_z: "これまでの相手のタイム指数の偏差",
  rl_after_n5: "近5走の相手の、その後の出走数", rl_after_top3_5: "近5走の相手の、その後の3着内率",
  crit_rate: "調教の短評の3着内率", crit_n: "調教の短評の元の走数", crit_rel: "調教の短評の3着内率（出走馬の平均との差）",
  crit_rank: "調教の短評の3着内率の順位", crit_prev_diff: "調教の短評の3着内率（前走からの変化）", trank_prev_diff: "調教評価の前走からの変化",
  cm_mark_rate: "厩舎コメントの印の3着内率", cm_mark_rel: "厩舎コメントの印の3着内率（出走馬の平均との差）", cm_mark_rank: "厩舎コメントの印の順位", cm_mark_prev_diff: "厩舎コメントの印の3着内率（前回との差）",
  tt_fin_z: "最終追切の時計", tt_fin_adj: "最終追切の時計（追い方をそろえた比較）", tt_fin_1f: "最終追切のラスト1F", tt_fin_accel: "最終追切の終いの伸び",
  tt_fin_load: "最終追切の追い方", tt_fin_slope: "最終追切が坂路", tt_fin_wood: "最終追切がウッド", tt_fin_days: "最終追切からの日数", tt_fin_jockey: "最終追切に騎手が乗ったか",
  tt_fin_awase: "最終追切の併せ馬の着差", tt_fin_awase_load: "最終追切の併せ馬の相手との追い方の差", tt_best_adj: "調教の一番良い時計", tt_mean_adj: "調教の時計の平均",
  tt_trend: "最終追切とそれまでの差", tt_n: "調教の本数", tt_n14: "2週間以内の調教の本数", tt_hard_n: "強めに追った本数", tt_fast_n: "速い時計の本数",
  tt_awase_n: "併せ馬の本数", tt_awase_win: "併せ馬の勝ち越し", tt_fin_vs_last: "最終追切の前走との差", tt_fin_vs_mean5: "最終追切の近5走との差", tt_n_vs_last: "調教の本数の前走との差",
  tt_fin_z_rel: "最終追切の時計の、出走馬平均との差", tt_fin_z_rank: "最終追切の時計の順位", tt_fin_adj_rel: "最終追切の時計（追い方をそろえた比較）の、出走馬平均との差",
  tt_fin_adj_rank: "最終追切の時計（追い方をそろえた比較）の順位", tt_fin_1f_rel: "最終追切のラスト1Fの、出走馬平均との差", tt_fin_1f_rank: "最終追切のラスト1Fの順位",
  tt_best_adj_rel: "調教の一番良い時計の、出走馬平均との差", tt_best_adj_rank: "調教の一番良い時計の順位",
  pop_last1: "前走の人気", mktp_last1: "前走の市場の勝率", lodds_last1: "前走の単勝オッズ", pop_mean5: "近5走の人気の平均",
  beat_last1: "前走の、人気と着順の差", beat_mean5: "近5走の、人気と着順の差", favfail_n5: "近5走で3番人気以内なのに4着以下",
  c4_rate: "このコースで、ふだんの4角の位置からの3着内率", c4_adv: "このコースで、ふだんの4角の位置の有利さ", c4_bias: "このコースの前残りの強さ", c4_n: "このコース・その位置の走の数",
};
export const featureLabel = (name: string) => LABELS[name] ?? name;

export type GroupContribution = { group: ShapGroup; phi: number; top: { name: string; phi: number }[] };

/** 1頭の SHAP（features と同じ並び）を観点ごとに足す。top は観点の中で寄与の大きい項目（絶対値の大きい順に3つ）. */
export function groupShap(features: string[], phi: number[]): GroupContribution[] {
  const out = new Map<ShapGroup, GroupContribution>();
  features.forEach((name, k) => {
    const g = shapGroupOf(name);
    if (!g) return;
    const c = out.get(g) ?? { group: g, phi: 0, top: [] };
    c.phi += phi[k];
    c.top.push({ name, phi: phi[k] });
    out.set(g, c);
  });
  for (const c of out.values()) c.top = c.top.sort((a, b) => Math.abs(b.phi) - Math.abs(a.phi)).slice(0, 3);
  return SHAP_GROUPS.filter((g) => out.has(g)).map((g) => out.get(g)!);
}

/**
 * SHAP の寄与（log-odds）を、AIスコア（勝率の出走馬の中での偏差値。2026-11-28 までは3着以内確率）の「点」に直す。
 * 内訳を全部足すと、AIスコア − 50 にぴったり一致する（確率の pt を足すのとは違い、近似ではない）。
 *   AIスコア − 50 = 10 × (p_i − 平均) ÷ 標準偏差、p_i − 平均 = Σ_j (p_i − p_j) ÷ 頭数
 *   2頭の確率の差 p_i − p_j = s_ij × (L_i − L_j)。s_ij はその2頭の間の傾き（確率の差 ÷ log-odds の差。同じなら p(1−p)）
 *   L_i − L_j = Σ_項目 (φ_ik − φ_jk)（合計3にそろえる補正は全馬同じなので消える）
 *   → 項目 k の点 = 10 ÷ (頭数 × 標準偏差) × Σ_j s_ij × (φ_ik − φ_jk)
 * phis：出走馬ごとの SHAP（features と同じ並び）、probs：画面に出す確率（AIスコアのもと＝勝率。同じ馬の並び）.
 */
export function scorePoints(phis: number[][], probs: number[]): number[][] {
  const n = probs.length;
  const mean = probs.reduce((a, x) => a + x, 0) / (n || 1);
  const sd = Math.sqrt(probs.reduce((a, x) => a + (x - mean) * (x - mean), 0) / (n || 1));
  const m = phis[0]?.length ?? 0;
  const out = probs.map(() => new Array<number>(m).fill(0));
  if (!(sd > 0)) return out;
  const L = probs.map((p) => Math.log(p / (1 - p)));
  const scale = 10 / (n * sd);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const dl = L[i] - L[j];
      const s = Math.abs(dl) < 1e-12 ? probs[i] * (1 - probs[i]) : (probs[i] - probs[j]) / dl;
      for (let k = 0; k < m; k++) out[i][k] += s * (phis[i][k] - phis[j][k]);
    }
    for (let k = 0; k < m; k++) out[i][k] *= scale;
  }
  return out;
}

export type GroupPoints = { group: ShapGroup; phi: number; points: number; top: { name: string; phi: number; points: number }[] };

/** 1頭の SHAP と点を観点ごとに足す。top は観点の中で点の絶対値が大きい項目3つ. */
export function groupPoints(features: string[], phi: number[], points: number[], limit = 3): GroupPoints[] {
  const out = new Map<ShapGroup, GroupPoints>();
  features.forEach((name, k) => {
    const g = shapGroupOf(name);
    if (!g) return;
    const c = out.get(g) ?? { group: g, phi: 0, points: 0, top: [] };
    c.phi += phi[k];
    c.points += points[k];
    c.top.push({ name, phi: phi[k], points: points[k] });
    out.set(g, c);
  });
  for (const c of out.values()) c.top = c.top.sort((a, b) => Math.abs(b.points) - Math.abs(a.points)).slice(0, limit);
  return SHAP_GROUPS.filter((g) => out.has(g)).map((g) => out.get(g)!);
}
