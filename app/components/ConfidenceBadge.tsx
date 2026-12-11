import { confidenceClass, confidenceLabel, type RaceConfidence } from "@/app/lib/raceBets";

/** 的中期待度（2026-12-11）：堅い／普通／荒れ小／荒れ中／荒れ大 と確率（2026-12-11 依頼者の指示で「的中期待度」の文言は出さない）。レース詳細のレース条件の右と、レース一覧で使う */
export function ConfidenceBadge({ c }: { c: RaceConfidence }) {
  return <span className={"race-confidence conf-" + confidenceClass(c.label)}
    title="1〜3着がすべて印の馬（消を除く）で決まる確率。過去（2024〜2026年）に実際に印で決まった割合は 堅い 75%・普通 49%・荒れ小 39%・荒れ中 31%・荒れ大 23%。堅いほど配当は安い">
    <span className="conf-main"><b>{c.label}</b><b className="conf-prob">{Math.round(c.prob * 100)}%</b></span>
  </span>;
}


/** レース一覧に出すため、詳細を開いたときの的中期待度を端末に保存する（2026-12-11。一覧は各レースの予想を計算しないので、開いたレースだけ出る） */
const KEY = (raceId: string) => "race-confidence:" + raceId;
export function saveConfidence(raceId: string, c: RaceConfidence | null) {
  try { if (c) window.localStorage.setItem(KEY(raceId), JSON.stringify({ ...c, savedAt: Date.now() })); } catch { /* 保存できなくても表示は続ける */ }
}
export function readConfidence(raceId: string): RaceConfidence | null {
  try {
    const v = JSON.parse(window.localStorage.getItem(KEY(raceId)) ?? "null") as RaceConfidence | null;
    // 言葉は保存した確率から付け直す（区切りを変えても古い保存分が合う）
    return v && typeof v.prob === "number" ? { prob: v.prob, label: confidenceLabel(v.prob) } : null;
  } catch { return null; }
}
