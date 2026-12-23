// 会員向けの中身を含むファイル（*.json.gz.enc）を読む。作るのは scripts/ml/secret_files.py（gzip → openssl enc -aes-256-cbc -pbkdf2 -iter 200000）。
// 鍵は環境変数 TRAINING_TIMES_KEY
import { createDecipheriv, pbkdf2Sync } from "node:crypto";
import { gunzipSync } from "node:zlib";

export function decryptJson<T>(data: Buffer, key: string): T {
  if (data.subarray(0, 8).toString("latin1") !== "Salted__") throw new Error("暗号化ファイルの形が違う");
  const derived = pbkdf2Sync(key, data.subarray(8, 16), 200000, 48, "sha256");
  const decipher = createDecipheriv("aes-256-cbc", derived.subarray(0, 32), derived.subarray(32, 48));
  return JSON.parse(gunzipSync(Buffer.concat([decipher.update(data.subarray(16)), decipher.final()])).toString("utf8")) as T;
}
