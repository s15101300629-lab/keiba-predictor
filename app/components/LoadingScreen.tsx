/** 画面の真ん中に出す読み込み中の表示（2026-12-17。トップの一覧・レース詳細の初回取得で同じものを使う） */
export function LoadingScreen({ message }: { message: string }) {
  return (
    <div className="loading-screen" role="status" aria-live="polite">
      <span className="loading-screen-spinner" aria-hidden="true" />
      <span className="loading-screen-text">{message}</span>
    </div>
  );
}

/** 画面全体を少し暗くして、真ん中にスピナーを出す（その間はタップできない）。2026-12-18、馬場の想定を変えて計算し直す間に使う */
export function BusyOverlay({ message }: { message: string }) {
  return (
    <div className="busy-overlay" role="status" aria-live="polite" aria-busy="true">
      <div className="busy-overlay-box">
        <span className="loading-screen-spinner" aria-hidden="true" />
        <span className="loading-screen-text">{message}</span>
      </div>
    </div>
  );
}
