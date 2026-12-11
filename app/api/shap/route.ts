// AIスコアの内訳（観点ごとの点。SHAP）を、内訳を開いたときにだけ計算する（2026-11-25、表示を速くするため）。
// 前はレース詳細の API がレースを開くたびに全馬の SHAP を計算していた（18頭で約0.6秒。ページをためた後は待ち時間の約6割）。
// 画面は、レース詳細の API が返す各馬の本体の入力（inputRow。☆の /api/longshot と同じ）と勝率を送る。
// 2026-11-29 から AIスコアは勝率の偏差値なので、内訳も勝率のモデル（model_win.json）の SHAP で出す（それまでは3着以内のモデル）。
// 観点の点（scorePoints）と順位は出走馬全部の SHAP を比べて出すので、1頭の内訳でもレースの全馬の分を計算する。結果はためて使い回す
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { NextResponse } from "next/server";
import type { Model } from "@/app/lib/ml/model";
import { treeShap } from "@/app/lib/ml/shap";
import { groupPoints, scorePoints, shapGroupOf } from "@/app/lib/ml/shapGroups";

const groupFeatures = (features: string[], group: string) => features.filter((f) => shapGroupOf(f) === group);
import { emptyReason, rankItems, type RankItem } from "@/app/lib/ml/featureRank";

export const runtime = "nodejs";

type Row = { key: string; inputRow: (number | null)[]; probability: number };
export type ShapGroupOut = { group: string; phi: number; points: number; top: RankItem[]; note?: string; grade?: string };
// 調教の10段階（S+〜D−。2026-12-11、依頼者の指示。5段階を上下半分に）：観点の SHAP×T（phi）を、過去の分布で決めた下限（training_grade.json）で段階に。
// 調教・調教師・馬主生産者（調教のまとまりの3つ）。データがない馬は付けない
type Cuts = Record<string, number>; // S+〜D+ の下限（D− はそれ未満）
type GradeCuts = { groups: Record<string, { cutoffs: Cuts }> };
let gradePromise: Promise<GradeCuts | null> | null = null;
const loadGrade = () => (gradePromise ??= readFile(path.join(process.cwd(), "data", "ml", "training_grade.json"), "utf8")
  .then((t) => JSON.parse(t) as GradeCuts).catch(() => null));
const GRADES = ["S+", "S−", "A+", "A−", "B+", "B−", "C+", "C−", "D+"];
// 馬主・生産者だけ5段階（S・A・B・C・D）。10段階に細かく切ると上位の順序が逆転するため（2026-12-11、依頼者の指示。history.md）。
// 5段階の下限は10段階の下限から取れる：S＝S−の下限、A＝A−、B＝B−、C＝C−（上から10・30・70・90%）
const FIVE = ["S", "A", "B", "C"] as const;
const gradeOf = (phi: number, c: Cuts, group: string) => group === "馬主・生産者"
  ? FIVE.find((g) => phi >= c[g + "−"]) ?? "D"
  : GRADES.find((g) => phi >= c[g]) ?? "D−";

let modelPromise: Promise<Model> | null = null;
const loadModel = () => (modelPromise ??= readFile(path.join(process.cwd(), "data", "ml", "model_win.json"), "utf8").then((t) => JSON.parse(t) as Model));
// メリハリの補正の T（calibration.json の win。レース詳細の API と同じ。なければ 1）。画面の勝率は σ(T × 木の log-odds) を合計1にそろえたものなので、
// SHAP（木の log-odds の内訳）に T を掛けてから点に直すと、全観点の点の合計が AIスコア − 50 にぴったり一致する（2026-11-29。前は約 1/T 倍だった）
let tPromise: Promise<number> | null = null;
const loadT = () => (tPromise ??= readFile(path.join(process.cwd(), "data", "ml", "calibration.json"), "utf8")
  .then((t) => { const v = (JSON.parse(t) as { win?: number }).win; return typeof v === "number" && v > 0 ? v : 1; }).catch(() => 1));

// 同じ入力（同じレース・同じ入力の行）の結果をためる（新しいものから 50 件）
const cache = new Map<string, Record<string, ShapGroupOut[]>>();

export async function POST(request: Request) {
  const t0 = performance.now();
  let body: { rows?: Row[] };
  try { body = await request.json(); } catch { return NextResponse.json({ ok: false, error: "JSON が読めない" }, { status: 400 }); }
  const rows = body.rows ?? [];
  if (!rows.length) return NextResponse.json({ ok: false, error: "rows がない" }, { status: 400 });
  const [model, T, gradeCuts] = await Promise.all([loadModel(), loadT(), loadGrade()]);
  if (rows.some((r) => !Array.isArray(r.inputRow) || r.inputRow.length !== model.features.length || !(r.probability > 0))) {
    // モデルが変わった後に、前の入力が送られてきたとき（画面のためた結果）。取り直してもらう
    return NextResponse.json({ ok: false, error: "入力の項目の数がモデルと合わない（レースを更新してから開き直す）" }, { status: 409 });
  }
  const key = createHash("sha1").update(JSON.stringify([model.trees.length, T, gradeCuts, rows])).digest("hex");
  let groups = cache.get(key);
  const hit = !!groups;
  if (!groups) {
    const feats = rows.map((r) => Object.fromEntries(model.features.map((name, k) => [name, r.inputRow[k] ?? Number.NaN])));
    const phis = feats.map((f) => treeShap(model, f).map((x) => x * T));
    const pts = scorePoints(phis, rows.map((r) => r.probability));
    // 主な項目：点の大きい順に、順位で表せる項目を3つ（短い名前＋出走馬の中の順位。2026-12-08、依頼者の指示。featureRank.ts）
    const valuesOf = (name: string) => feats.map((f) => f[name]);
    groups = Object.fromEntries(rows.map((r, i) => [r.key, groupPoints(model.features, phis[i], pts[i], Infinity).map((g) => ({
      group: g.group, phi: g.phi, points: g.points,
      top: rankItems(g.top.map((t) => t.name), valuesOf, i),
    })).map((g) => g.top.length ? g : { ...g, note: emptyReason(groupFeatures(model.features, g.group), valuesOf, i) || "順位で表せる項目なし" })
      .map((g) => {
        const c = gradeCuts?.groups?.[g.group]?.cutoffs;
        if (!c) return g;
        const has = g.group === "調教" ? Number.isFinite(feats[i].train_rank) : groupFeatures(model.features, g.group).some((f) => Number.isFinite(feats[i][f]));
        return has ? { ...g, grade: gradeOf(g.phi, c, g.group) } : g;
      })]));
    cache.set(key, groups);
    if (cache.size > 50) cache.delete(cache.keys().next().value!);
  }
  const ms = performance.now() - t0;
  return NextResponse.json({ ok: true, groups, cached: hit }, { headers: { "Server-Timing": `shap;dur=${ms.toFixed(1)}`, "Cache-Control": "no-store" } });
}
