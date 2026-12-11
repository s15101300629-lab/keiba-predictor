import { confidenceClass, type RaceConfidence } from "@/app/lib/raceBets";

/** 的中期待度（2026-12-11）：堅い／普通／荒れそう と確率。レース詳細のレース条件の右と、レース一覧で使う */
export function ConfidenceBadge({ c }: { c: RaceConfidence }) {
  return <span className={"race-confidence conf-" + confidenceClass(c.label)}
    title="的中期待度：1〜3着がすべて印の馬（消を除く）で決まる確率。過去（2024〜2026年）に実際に印で決まった割合は 堅い 75%・普通 49%・荒れそう 31%。堅いほど配当は安い">
    <small>的中期待度</small><span className="conf-main"><b>{c.label}</b><b className="conf-prob">{Math.round(c.prob * 100)}%</b></span>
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
    return v && typeof v.prob === "number" && typeof v.label === "string" ? { prob: v.prob, label: v.label } : null;
  } catch { return null; }
}
