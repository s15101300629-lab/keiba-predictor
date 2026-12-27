// 毎日の答え合わせで、その日の全レース・全項目の一致テスト（2026-11-24、依頼者の案 5）。
//   node --experimental-strip-types scripts/ml/parity_day.ts 2026-11-29   # → data/ml/day_check/parity/2026-11-29.json
// check_jra_day.py が書く data/ml/day_check/inputs/日付.json.gz の、Python で計算した本体の入力（x）と、
// アプリと同じ TS の計算（store.json から）を比べる。その日が store の最終日より後のとき（＝アプリが予測するときと同じ状態）だけ意味がある
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { decryptJson } from "../../app/lib/ml/secret.ts";
import { commentFeatures, type CommentMark, type CommentState } from "../../app/lib/ml/comment.ts";
import { MEMBER_FEATURES, trainingFeatures, type TrainingHorse, type TrainingState } from "../../app/lib/ml/training.ts";
import { loadSide, sideOf } from "./tt_side.ts";
import type { Store } from "../../app/lib/ml/features.ts";
import { predictProbability, type Model } from "../../app/lib/ml/model.ts";
import { runParity, type Row } from "./parity_core.ts";

const root = new URL("../../data/ml/", import.meta.url);
const date = process.argv[2];
type H = { n: number; horse: string; top3: number; x: (number | null)[]; meta?: Record<string, string | null>; foreign?: boolean; extra?: Store["horses"][string] };
const inp = JSON.parse(gunzipSync(readFileSync(new URL(`day_check/inputs/${date}.json.gz`, root))).toString("utf8")) as {
  tt_side?: boolean; model_dir?: string; features: string[]; races: { race_id: string; date: string; turn: number | null; sband: number | null; horses: H[] }[] };
const store = JSON.parse(readFileSync(new URL("store.json", root), "utf8")) as Store;
const isPre = inp.model_dir === "pre"; // 調教タイムが取れなかった日（調教タイムなしの一式）
const model = JSON.parse(readFileSync(new URL(isPre ? "pre/model.json" : "model.json", root), "utf8")) as Model;
// 外国馬の扱い（アプリの loadMlAssets と同じファイル）
const readOv = (name: string) => { try { return JSON.parse(readFileSync(new URL(`../overseas/${name}`, root), "utf8")); } catch { return null; } };
store.jockeyCareer = readOv("jockey_career.json")?.jockeys ?? undefined;
store.ratingInit = readOv("rating_init.json")?.coef ?? null;
const out: Record<string, unknown> = { date, storeLastDate: store.lastDate };
if (((inp.model_dir ?? "") !== "" && !isPre) || date <= store.lastDate || inp.features.join() !== model.features.join()) {
  out.skipped = "その日が store の最終日以前か、本番と違うモデルの入力なので比べない";
} else {
  const rows: Row[] = inp.races.flatMap((r) => r.horses.map((h) => ({
    race_id: r.race_id, date: r.date, horse: h.horse, turn: r.turn, sband: r.sband, foreign: h.foreign, extra: h.extra,
    jockey: h.meta?.jockey ?? null, trainer: h.meta?.trainer ?? null, owner: h.meta?.owner ?? null, breeder: h.meta?.breeder ?? null,
    sire_id: h.meta?.sire_id ?? null, bms_id: h.meta?.bms_id ?? null, critic: h.meta?.critic ?? null,
    features: Object.fromEntries(inp.features.map((f, k) => [f, h.x[k]])), pred: h.top3,
  })));
  // 調教タイム・厩舎コメントの印：アプリと同じ計算（training_state.json.gz.enc と当日のページ）を Python の値と比べる
  const side = inp.tt_side ? loadSide(`day_${date}`) : null;
  if (inp.tt_side && !side) throw new Error("調教タイムの列を読めない（TRAINING_TIMES_KEY が要る）");
  if (side) for (const row of rows) Object.assign(row.features, sideOf(side, row.race_id, row.features.umaban!));
  const statePath = new URL("training_state.json.gz.enc", root), pagePath = new URL(`cache/tt_day_${date}.json`, root), commentPath = new URL(`cache/cm_day_${date}.json`, root);
  if (side && existsSync(statePath) && existsSync(pagePath)) {
    const state = decryptJson<TrainingState & { comment?: CommentState }>(readFileSync(statePath), process.env.TRAINING_TIMES_KEY!.trim());
    const pages = new Map((JSON.parse(readFileSync(pagePath, "utf8")) as { race_id: string; horses: TrainingHorse[] }[]).map((p) => [p.race_id, p.horses]));
    const comments = new Map((existsSync(commentPath) ? JSON.parse(readFileSync(commentPath, "utf8")) as { race_id: string; horses: CommentMark[] }[] : []).map((p) => [p.race_id, p.horses]));
    const used = MEMBER_FEATURES.filter((c) => model.features.includes(c));
    let checked = 0; const bad: unknown[] = [];
    for (const race of inp.races) {
      const got = trainingFeatures(state, pages.get(race.race_id) ?? [], date);
      const marks = state.comment ? commentFeatures(state.comment, comments.get(race.race_id) ?? [], race.horses.map((h) => h.n)) : new Map<number, Record<string, number>>();
      for (const h of race.horses) for (const c of used) {
        const e = sideOf(side, race.race_id, h.n)[c];
        const a = got.get(h.n)?.[c] ?? marks.get(h.n)?.[c] ?? NaN;
        checked++;
        if (!(e === null ? Number.isNaN(a) : Math.abs(a - e) <= 1e-9)) bad.push({ race_id: race.race_id, umaban: h.n, name: c }); // 値は出さない（会員向け）
      }
    }
    out.trainingTimes = { columns: used.length, checked, failures: bad.length, examples: bad.slice(0, 20) };
    if (bad.length) process.exitCode = 1;
  }
  // レーティングは store の最終日の点数（その日は store より後なので、Python の値と同じはず。外国馬の初めの値も TS で計算して比べる）
  const r = runParity(store, model, rows, true, true);
  Object.assign(out, { races: inp.races.length, rows: r.rows, failures: r.failures, worstFeature: r.worstFeature, worstPred: r.worstPred,
    byFeature: Object.entries(r.mismatches.reduce((m, x) => ({ ...m, [x.name]: (m[x.name] ?? 0) + 1 }), {} as Record<string, number>)).sort((a, b) => b[1] - a[1]),
    examples: r.mismatches.slice(0, 50) });
  void predictProbability;
}
mkdirSync(new URL("day_check/parity/", root), { recursive: true });
writeFileSync(new URL(`day_check/parity/${date}.json`, root), JSON.stringify(out, null, 1) + "\n");
console.log(JSON.stringify({ ...out, examples: undefined }));
if ((out.failures as number) > 0) process.exitCode = 1;
