// モデルの一式は2つ：本番（data/ml。調教タイム入り）と、調教タイムの公開前・読めないとき用（data/ml/pre。scripts/ml/pre_models.py）。
// 画面が送ってくる入力（inputRow）の項目数で、どちらの一式で作った入力かを見分ける
import { readFile } from "node:fs/promises";
import path from "node:path";

const DIRS = ["", "pre"];

/** data/ml と data/ml/pre の同じ名前のファイルを読む関数を作る（一度読んだらためる。なければその分は飛ばす）. */
export function modelSetLoader<T>(name: string): () => Promise<{ dir: string; data: T }[]> {
  let promise: Promise<{ dir: string; data: T }[]> | null = null;
  return () => (promise ??= Promise.all(DIRS.map((dir) => readFile(path.join(process.cwd(), "data", "ml", dir, name), "utf8")
    .then((text) => ({ dir, data: JSON.parse(text) as T })).catch(() => null)))
    .then((sets) => {
      const ok = sets.filter((s) => s !== null);
      if (!ok.length) promise = null; // 次のリクエストで読み直す
      return ok;
    }));
}
