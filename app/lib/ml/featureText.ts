// 観点別の「主な項目」で、入力の値を意味の分かる言葉に直す（2026-12-08、依頼者の指示）。
// 値そのものの定義は scripts/ml/features.py・app/lib/ml/features.ts・app/lib/pedigree.ts。ここは表示の言い換えだけで、モデル・計算は変えない。
// 推測で言葉を足さない：定義から言えること（割合→%、順位÷頭数→○頭中○位、偏差→偏差値、1000mあたりの秒→今回の距離での秒など）だけを書く。
// 「得意」「苦手」のような判定の言葉は、基準を依頼者が決めるまで付けない（倍率は「平均の○倍」のまま）。

export type FeatureTextContext = {
  /** 出走馬の数（順位÷頭数・割合を頭数に戻す） */
  n: number;
  /** 今回の距離（m）。1000mあたりの秒を今回の距離の秒に直す */
  distance: number | null;
};

const VENUES = ["", "札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉"];
const GOINGS = ["良", "稍重", "重", "不良"];
const SEXES = ["牡", "牝", "セン"];
const TRAIN_RANKS: Record<number, string> = { 4: "A", 3: "B", 2: "C", 1: "D" };

const r1 = (x: number) => (Math.round(x * 10) / 10).toFixed(1);
const r2 = (x: number) => (Math.round(x * 100) / 100).toFixed(2);
const sign = (x: number, s: string) => (x > 0 ? "+" : x < 0 ? "−" : "±") + s;
const pct = (x: number) => Math.round(x * 100) + "%";
const pt = (x: number) => sign(x, String(Math.abs(Math.round(x * 1000) / 10))) + "pt";
const times = (x: number) => `平均の${r2(x)}倍`;
const dev = (z: number) => `偏差値${r1(50 + 10 * z)}`;
// 順位÷頭数（1位＝1/頭数）→ ○頭中○位
const rankOf = (v: number, c: FeatureTextContext) => `${c.n}頭中${Math.max(1, Math.round(v * c.n))}位`;
// 0〜1 の成分（1着＝100・最下位＝0 など）
const score100 = (x: number) => String(Math.round(x * 100));

/** 1000mあたりの秒の値（大きいほど速い）→「1000mあたり+0.12秒（今回の2200mで+0.26秒）」. */
function sec1000(x: number, c: FeatureTextContext, fast = "速い", slow = "遅い") {
  const word = x > 0 ? fast : x < 0 ? slow : "同じ";
  // 2026-12-08（依頼者「もっとシンプルに」）：今回の距離に直した秒だけ出す。距離がなければ1000mあたり
  return c.distance ? `${r1(Math.abs(x) * c.distance / 1000)}秒${word}` : `1000mあたり${r2(Math.abs(x))}秒${word}`;
}

/** 「得意」「苦手」の基準（2026-12-08、依頼者の決定。道悪と同じ）：平均（見込み）の1.1倍以上で得意、0.9倍以下で苦手、30走未満は「データが少ない」 */
export const JUDGE_HIGH = 1.1;
export const JUDGE_LOW = 0.9;
export const JUDGE_MIN_STARTS = 30;
export function judge(ratio: number, starts: number | null, good = "得意", bad = "苦手", plain = "普通"): string {
  if (starts !== null && starts < JUDGE_MIN_STARTS) return "データが少ない";
  return ratio >= JUDGE_HIGH ? good : ratio <= JUDGE_LOW ? bad : plain;
}
// 倍率の項目と、その元の走数の項目（同じ入力の行にあるもの）。走数がある倍率にだけ「得意」「苦手」を付ける
export const RATIO_STARTS: Record<string, string> = {
  bff_f_course_aff: "bff_f_course_n", jk3_course_aff: "jk3_course_n", jk3_venue_aff: "jk3_venue_n",
};

type Fmt = (v: number, c: FeatureTextContext) => string;

// 項目ごとの言い換え。ここにない項目は数値のまま（小数2桁）
const F: Record<string, Fmt> = {};
const set = (names: string[], f: Fmt) => { for (const n of names) F[n] = f; };

// 割合（0〜1）→ %
set(["surface_top3", "dist_top3", "venue_top3", "wet_top3", "jockey_top3", "jockey_venue_top3", "jockey_course_top3",
  "hp_top3", "sp_top3", "trainer_top3", "trainer_venue_top3", "owner_top3_y", "owner_top3_py", "breeder_top3_y", "breeder_top3_py",
  "jockey_top3_py", "trainer_top3_py", "sc_top3", "scp_top3", "sim_straight_top3", "band_straight_top3", "band_elev_top3", "band_both_top3",
  "c4_rate", "lv_after_top3", "pb_band_top3", "pb_going_top3", "pb_recent_top3", "pb_f_band_top3", "ped_top3",
  "jc_prev_top3_py", "jk3_course_top3", "jk3_venue_top3", "rl_after_top3_5", "crit_rate", "pb_win",
  "nige_rate", "senko_rate", "h2h_ahead", "field_front_ratio", "umaban_ratio"], (v) => pct(v));
set(["ab_wmean_close", "cond_ab_close"], (v) => "出走馬の" + pct(v));
set(["mktp_last1"], (v) => pct(v));
// 割合の差 → pt
set(["jc_delta_py", "jc_delta_ty"], (v) => v === 0 ? "同じ騎手（差なし）" : "前走の騎手より " + pt(v));
set(["c4_adv"], (v) => "平均より " + pt(v));
set(["c4_bias"], (v) => "前の位置と後ろの位置の3着内率の差 " + pt(v));
set(["crit_rel"], (v) => "平均より " + pt(v));
set(["crit_prev_diff"], (v) => "前走のときより " + pt(v));
set(["h2h_adj"], (v) => "見込みより " + pt(v));
// 出走馬の中の順位（順位÷頭数）
set(["ab_wmean_rank", "ab_best_rank", "ag_dev_wmean_rank", "cond_ab_rank", "elom_rank", "elos_rank", "abd_w_rank", "abn_w_rank",
  "rank_tidx_mean5", "rank_tidx_best5", "rank_prize_ratio_mean5", "rl_elo_wall_rank", "rl_ab_wall_rank", "crit_rank"], rankOf);
set(["rel_pos_rank"], (v, c) => `前から${Math.max(1, Math.round(v * c.n))}番目（${c.n}頭中）`);
// 自分より上の評価の馬の数÷頭数（features.ts の train_rank_pos）
set(["train_rank_pos"], (v, c) => `${c.n}頭中${Math.round(v * c.n) + 1}位`);
// 偏差 → 偏差値
set(["ab_wmean_z", "ab_best_z", "ag_dev_wmean_z", "elom_z", "elos_z", "rl_elo_wall_z", "rl_ab_wall_z"], (v) => dev(v));
// 能力指数・タイム指数（1000mあたりの秒。大きいほど速い）
set(["ab_wmean", "ab_best", "ab_last", "tidx_mean5", "tidx_best5", "tidx_last1", "sc_ab_best", "sc_ab_mean", "scp_ab_best",
  "cond_ab", "abd_w", "abn_w", "rl_ab_wall", "rl_ab3_wall", "lv_field_tidx"], (v, c) => "標準より" + sec1000(v, c));
set(["ab_wmean_dmax", "ab_best_dmax", "cond_ab_dmax", "abd_w_dmax", "abn_w_dmax"], (v, c) => v === 0 ? "トップ" : "トップより" + sec1000(v, c));
set(["ab_wmean_dmean", "ab_best_dmean", "rel_tidx_mean5", "rel_tidx_best5"], (v, c) => "平均より" + sec1000(v, c));
set(["ab_wmean_d3", "cond_ab_d3", "abd_w_d3", "abn_w_d3"], (v, c) => "3番手より" + sec1000(v, c));
set(["ab_wmean_dtop3", "cond_ab_dtop3"], (v, c) => "上位3頭より" + sec1000(v, c));
set(["ab_wmean_top3_gap", "cond_ab_top3_gap"], (v, c) => "上位3頭が平均より" + sec1000(v, c));
set(["ab_std", "ab_wmean_fstd"], (v, c) => sec1000(v, c, "", "") + "の幅");
set(["ab_trend"], (v, c) => "1走ごとに" + sec1000(v, c, "速くなっている", "遅くなっている"));
set(["fit_dist", "fit_venue", "fit_shape", "fit_going", "fit_turn", "fit_change"], (v, c) => "ふだんより" + sec1000(v, c));
set(["fit_surface"], (v, c) => "全体より" + sec1000(v, c));
set(["pace_hi", "pace_sl"], (v, c) => "ふだんより" + sec1000(v, c));
set(["g_last2"], (v, c) => "前々走より" + sec1000(v, c));
set(["g_m3_m10"], (v, c) => "近10走より" + sec1000(v, c));
set(["g_last_best"], (v, c) => v === 0 ? "前走が最高" : "最高より" + sec1000(v, c));
set(["g_layoff"], (v, c) => "休み明けで" + sec1000(v, c));
set(["sc_strong_ab"], (v, c) => "見込みより" + sec1000(v, c));
// 推定上がり・位置（秒）
set(["ag_dev_wmean", "ag_dev_best"], (v) => `レース平均より${r2(Math.abs(v))}秒${v >= 0 ? "速い" : "遅い"}`);
set(["ag_dev_wmean_dmean"], (v) => `平均より${r2(Math.abs(v))}秒${v >= 0 ? "速い" : "遅い"}`);
set(["ag_dev_wmean_dmax"], (v) => v === 0 ? "トップ" : `トップより${r2(Math.abs(v))}秒遅い`);
set(["ag_dev_wmean_fstd"], (v) => `${r2(v)}秒の幅`);
set(["early_gap_wmean", "early_gap_best"], (v) => `ゴール前600mで先頭から${r2(v)}秒後ろ`);
set(["fade_wmean", "fade_best"], (v) => `レースの上がりより${r2(Math.abs(v))}秒${v <= 0 ? "速い" : "遅い"}`);
set(["ag_rank_wmean", "ag_rank_best"], (v) => `上がりがレースの上から${pct(v)}の位置`);
set(["h2h_margin"], (v) => `今回の相手に平均${r2(Math.abs(v))}秒${v >= 0 ? "先着" : "負け"}`);
// レーティング（初めは 1500）
set(["elom", "elos", "rl_elo_wall", "rl_elo3_wall"], (v) => `${Math.round(v)}点`);
set(["elom_dmax", "elos_dmax"], (v) => v === 0 ? "トップ" : `トップより${Math.round(Math.abs(v))}点低い`);
// 倍率
set(["bff_f_str", "bff_mf_str"], (v) => times(v));
set(["bff_f_course_aff", "bff_mf_course_aff"], (v) => "見込みの" + r2(v) + "倍");
set(["bff_f_venue_aff", "bff_mf_venue_aff"], (v) => "見込みの" + r2(v) + "倍");
set(["jk3_course_aff", "jk3_venue_aff"], (v) => "見込みの" + r2(v) + "倍");
set(["ped_heavy"], (v) => `良の${r2(v)}倍`);
set(["ped_wet"], (v) => `良の${r2(v)}倍`);
set(["ped_dist"], (v) => times(v));
set(["prize_ratio_last"], (v) => v > 1 ? `前走より上のクラス（賞金${r2(v)}倍）` : v < 1 ? `前走より下のクラス（賞金${r2(v)}倍）` : "前走と同じクラス");
set(["prize_ratio_mean5"], (v) => `賞金が近5走の${r2(v)}倍`);
set(["rel_prize_ratio_mean5"], (v) => `倍率が出走馬の平均より${r2(Math.abs(v))}${v >= 0 ? "大きい" : "小さい"}`);
// 0〜1 の成分（1着・同タイム＝100、最下位・2秒以上の差＝0）
set(["form_finish_mean", "last1_finish_c", "sc_fin_best"], (v) => `${score100(v)}点（100＝1着）`);
set(["form_time_mean"], (v) => `${score100(v)}点（100＝勝ち馬と同タイム）`);
set(["last1_time_c"], (v) => v <= 0 ? "2秒以上" : v >= 1 ? "勝ち（差なし）" : `${r1((1 - v) * 2)}秒`);
set(["form_raw", "field_form_mean", "lv_field_form", "lv_beaten_form", "lv_lost_form", "sc_strong"], (v) => `${score100(v)}点（100が最高）`);
set(["form_dev"], (v) => "偏差値" + r1(v));
// 位置取り（位置÷頭数）
set(["pos_first_mean", "pos_last_mean"], (v) => `前から${pct(v)}の位置`);
set(["pos_std"], (v) => `頭数の${pct(v)}の幅`);
// 過去走の人気
set(["pop_last1", "pop_mean5"], (v) => `頭数の上から${pct(v)}の人気`);
set(["lodds_last1"], (v) => `単勝${r1(Math.exp(v))}倍`);
set(["beat_last1", "beat_mean5"], (v) => v === 0 ? "人気どおり" : `人気より頭数の${pct(Math.abs(v))}${v > 0 ? "上" : "下"}の着順`);
// 数
set(["n_prior", "surface_n", "dist_n", "venue_n", "wet_n", "hp_n", "sp_n", "sc_n", "scp_n", "sim_straight_n", "band_straight_n", "band_elev_n",
  "band_both_n", "fit_dist_n", "fit_venue_n", "fit_shape_n", "fit_going_n", "fit_turn_n", "fit_change_n", "pace_hi_n", "pace_sl_n",
  "bff_f_course_n", "c4_n", "lv_after_n", "rl_after_n5", "h2h_n", "crit_n", "ab_n", "trainer_n", "trainer_venue_n", "trainer_n_py",
  "owner_n_y", "owner_n_py", "breeder_n_y", "breeder_n_py", "elom_n", "elos_n"], (v) => `${Math.round(v)}走`);
set(["jockey_n", "jockey_venue_n", "jockey_course_n", "jockey_n_py", "jk3_course_n", "jk3_venue_n"], (v) => `${Math.round(v)}騎乗`);
set(["victim_n5", "favfail_n5"], (v) => `${Math.round(v)}回`);
set(["g_up_streak"], (v) => `${Math.round(v)}走続けて上がった`);
set(["field_nige_cands", "field_front"], (v) => `${Math.round(v)}頭`);
// 単位のあるもの
set(["days_since_last"], (v) => `${Math.round(v)}日`);
set(["dist_change"], (v) => v === 0 ? "同じ距離" : `${sign(v, String(Math.abs(Math.round(v))))}m`);
set(["distance", "c_straight", "c_elev", "c_lap"], (v) => `${Math.round(v * 10) / 10}m`);
set(["weight", "body_weight"], (v) => `${Math.round(v * 10) / 10}kg`);
set(["weight_change", "body_weight_diff"], (v) => v === 0 ? "増減なし" : `${sign(v, String(Math.abs(v)))}kg`);
set(["age"], (v) => `${Math.round(v)}歳`);
set(["waku"], (v) => `${Math.round(v)}枠`);
set(["umaban"], (v) => `${Math.round(v)}番`);
set(["field_size"], (v) => `${Math.round(v)}頭`);
set(["prize_1st"], (v) => `${Math.round(v)}万円`);
set(["baba_moist"], (v) => `${r1(v)}%`);
set(["baba_moist_rel"], (v) => `ふだんより${sign(v, r1(Math.abs(v)))}pt`);
set(["baba_cushion"], (v) => r1(v));
// 番号を名前に
set(["venue"], (v) => VENUES[Math.round(v)] ?? String(v));
set(["surface"], (v) => (v === 0 ? "芝" : "ダート"));
set(["going"], (v) => GOINGS[Math.round(v)] ?? String(v));
set(["sex"], (v) => SEXES[Math.round(v)] ?? String(v));
set(["course_letter"], (v) => (["A", "B", "C", "D"][Math.round(v)] ?? String(v)) + "コース");
set(["train_rank"], (v) => TRAIN_RANKS[Math.round(v)] ?? String(v));
set(["train_rank_rel"], (v) => v === 0 ? "出走馬の平均と同じ" : `出走馬の平均より${r1(Math.abs(v))}段階${v > 0 ? "上" : "下"}`);
set(["trank_prev_diff"], (v) => v === 0 ? "前走と同じ" : `前走より${Math.abs(Math.round(v))}段階${v > 0 ? "上" : "下"}`);
set(["jockey_change"], (v) => (v ? "乗り替わりあり" : "前走と同じ騎手"));
set(["surface_change"], (v) => (v ? "芝ダ替わり" : "前走と同じ芝ダ"));
set(["last1_victim"], (v) => (v ? "あり" : "なし"));

/** 項目の値を言葉にする。値がない（その条件の走がないなど）は「データなし」. */
export function featureValueText(name: string, value: number | null, c: FeatureTextContext, starts: number | null = null): string {
  if (value === null || Number.isNaN(value)) return "データなし";
  const f = F[name];
  if (f && RATIO_STARTS[name] && starts !== null) return `${f(value, c)}（${judge(value, starts)}）`;
  if (f) return f(value, c);
  return Math.abs(value) >= 100 ? String(Math.round(value)) : String(Math.round(value * 100) / 100);
}

/** 言い換えのある項目（テストで全項目がそろっているか確かめる） */
export const featureTextNames = () => Object.keys(F);
