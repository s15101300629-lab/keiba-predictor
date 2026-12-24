import type { NextConfig } from "next";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

// 学習データの最終日（フッターに出す）。ビルドのときに store.json の先頭から読む
let dataUntil = "";
try { dataUntil = readFileSync("./data/ml/store.json", "utf8").slice(0, 200).match(/"lastDate"\s*:\s*"([\d-]+)"/)?.[1] ?? ""; } catch { /* なければ空 */ }

// モデルの版（model.json の中身のハッシュ）。再学習でモデルが変わると、端末に保存したレース詳細（AI予想）を使わず取り直す
let modelVersion = "";
try { modelVersion = createHash("sha1").update(readFileSync("./data/ml/model.json")).update(readFileSync("./data/ml/pre/model.json")).digest("hex").slice(0, 10); } catch { /* なければ空 */ }

const nextConfig: NextConfig = {
  env: { NEXT_PUBLIC_DATA_UNTIL: dataUntil, NEXT_PUBLIC_MODEL_VERSION: modelVersion },
  // AI予測のモデル・特徴量データ（scripts/ml/train.py が生成）をサーバー側で読むため同梱する
  outputFileTracingIncludes: {
    "/api/races/[raceId]": ["./data/ml/model.json", "./data/ml/pre/*.json", "./data/ml/store.json", "./data/ml/metrics.json", "./data/ml/training_state.json.gz.enc", "./data/ml/stack.json", "./data/ml/heavy_adjustment.json", "./data/ml/course_waku.json", "./data/ml/model_win.json", "./data/ml/model_top2.json", "./data/ml/model_longshot.json", "./data/ml/value_combine.json", "./data/ml/marks_backtest.json", "./data/ml/mark_bets_backtest.json", "./data/ml/calibration.json", "./data/ml/bets2_backtest.json", "./data/overseas/impute.json", "./data/overseas/runs.json"],
    "/api/longshot": ["./data/ml/model_longshot.json", "./data/ml/pre/model_longshot.json"],
    "/api/shap": ["model_win", "calibration", "training_grade"].flatMap((n) => [`./data/ml/${n}.json`, `./data/ml/pre/${n}.json`]),
  },
  // data/ml の読み込みは、使わない検証結果まで全部が API に同梱される（2026-12-23 で 243MB。Vercel の上限は 250MB）。API が読まないものを外す
  outputFileTracingExcludes: {
    "/api/**": ["seed_compare", "asof_*", "prev", "day_check", "day_bets", "longshot_seeds", "cache", "pre/cache", "screen_check", "star_threshold", "tt_side", "popular", "probe"]
      .map((d) => `./data/ml/${d}/**`).concat("./data/ml/parity*.json", "./data/ml/feature_comparison*.json"),
  },
};

export default nextConfig;
