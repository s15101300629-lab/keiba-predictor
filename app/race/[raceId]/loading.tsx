import { LoadingScreen } from "@/app/components/LoadingScreen";

// レース詳細へ移るとき、ページの準備ができるまで出す（2026-12-17）
export default function Loading() {
  return <main className="race-detail-shell"><LoadingScreen message="初回データを取得しています…" /></main>;
}
