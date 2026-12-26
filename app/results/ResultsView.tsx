"use client";
import { useMemo, useState } from "react";

export type Pick = { umaban: number; horse: string; p?: number; finish: number | null; pop: number | null; odds?: number | null; ai_rank?: number };
export type RaceDetail = {
  race_id: string; venue: string; race_no: number; race_name: string; course: string; going: string | null;
  ai_top3: Pick[]; result_top3: Pick[]; ai_hits: number; pop_hits: number;
};
export type Drift = { feature: string; flags: string[]; missing_day: number; missing_train: number; mean_z: number | null };
export type Day = { date: string; detail: RaceDetail[]; drift?: Drift[] | null };
type BetTicket = { key: string; marks: string[]; prob: number; odds: number | null; hit: boolean; pay: number; below?: boolean };
type BetMode = "high" | "prob" | "ev";
export type BetRace = {
  race_id: string; venue: string; race_no: number; race_name: string; shinba: boolean; payouts_ok: boolean; odds_ok: boolean;
  marks_rule?: string; // 印の決め方の版（"2026-12-06"＝◎○▲が AI の勝率1・2・3位。ないのはそれより前の決め方）
  marks: { n: number; horse: string; mark: string; ex?: boolean; rec?: string; finish: number | null; pop: number | null; win_pay: number; place_pay: number }[];
  grade?: string | null;
  // high（確率が高い＝画面の初期表示）は 2026-12-12 の分から
  bets: Record<"prob" | "ev", Record<string, BetTicket[]>> & { high?: Record<string, BetTicket[]> }; stars: { kind: string; key: string; hit: boolean; pay: number }[];
  // 発走前（5分前、なければ15分前）のオッズで決めた印・買い目（2026-12-16 から。scripts/odds/pre_odds.py）
  pre?: { source: string; at: string; has_combo: boolean; odds_ok: boolean; marks: BetRace["marks"]; bets: BetRace["bets"]; stars: BetRace["stars"] };
};
type Basis = "pre" | "final";
/** 見るオッズの時点に合わせたレース（pre のときは発走前の分に置き換え、ないレースは除く）. */
const byBasis = (rs: BetRace[], basis: Basis) => basis === "final" ? rs
  : rs.filter((r) => r.pre).map((r) => ({ ...r, odds_ok: r.pre!.odds_ok, marks: r.pre!.marks, bets: r.pre!.bets, stars: r.pre!.stars }));
export type BetDay = { date: string; races: BetRace[] };

const BET_TYPES = ["ワイド", "馬連", "馬単", "3連複", "3連単"];
const STAR_KINDS = ["ワイド◎-☆", "ワイド○-☆", "3連複◎○-☆"];
const MARKS = ["◎", "○", "▲", "☆", "△", "消"];
const MARKS_RULE = "2026-12-06"; // 今の印の決め方（app/lib/marks.ts）。AI印別の成績は、この決め方で付けた日だけで出す
const yen = (x: number) => x.toLocaleString("ja-JP") + "円";

/** 券種ごと：買ったレース数・点数・当たったレース数・払戻. */
function betStats(races: BetRace[], mode: BetMode) {
  const rows = BET_TYPES.map((t) => {
    let racesN = 0, points = 0, hitRaces = 0, ret = 0;
    for (const r of races) {
      const ts = r.bets[mode]?.[t] ?? [];
      if (!ts.length) continue;
      racesN++; points += ts.length; ret += ts.reduce((s, x) => s + x.pay, 0);
      if (ts.some((x) => x.hit)) hitRaces++;
    }
    return { label: t, racesN, points, hitRaces, ret };
  });
  const stars = STAR_KINDS.map((k) => {
    const ts = races.flatMap((r) => r.stars.filter((x) => x.kind === k));
    return { type: k.startsWith("3連複") ? "3連複" : "ワイド", label: k.replace("☆", " ☆").replace("複勝 ☆", "☆の複勝"), racesN: ts.length, points: ts.length, hitRaces: ts.filter((x) => x.hit).length,
      ret: ts.reduce((s, x) => s + x.pay, 0) };
  });
  return { rows, stars };
}

function markStats(races: BetRace[]) {
  const rows: { m: string; pick: (h: BetRace["marks"][number]) => boolean }[] = [
    ...MARKS.map((m) => ({ m, pick: (h: BetRace["marks"][number]) => h.mark === m })),
    { m: "△推奨", pick: (h) => h.mark === "△" && !!h.rec }, { m: "◎○▲割高", pick: (h) => !!h.ex },
  ];
  return rows.map(({ m, pick }) => {
    const hs = races.filter((r) => r.marks_rule === MARKS_RULE).flatMap((r) => r.marks.filter(pick));
    const n = hs.length;
    return { m, n, win: n ? hs.filter((h) => h.finish === 1).length / n : NaN, in3: n ? hs.filter((h) => h.finish != null && h.finish <= 3).length / n : NaN,
      winRoi: n ? hs.reduce((s, h) => s + h.win_pay, 0) / (100 * n) : NaN, placeRoi: n ? hs.reduce((s, h) => s + h.place_pay, 0) / (100 * n) : NaN };
  });
}

function BetSummary({ races, label, basis }: { races: BetRace[]; label: string; basis: Basis }) {
  const hasHigh = races.some((r) => r.bets.high);
  const [mode, setMode] = useState<BetMode>(hasHigh ? "high" : "prob");
  const [skip, setSkip] = useState(false);
  const rs = races.filter((r) => r.payouts_ok && r.odds_ok && !(skip && r.shinba) && (mode !== "high" || r.bets.high));
  const { rows, stars } = betStats(rs, mode);
  const total = rows.reduce((a, r) => ({ points: a.points + r.points, ret: a.ret + r.ret }), { points: 0, ret: 0 });
  const line = (r: { label: string; racesN: number; points: number; hitRaces: number; ret: number }, unit: string) => <tr key={r.label}>
    <th>{r.label}</th><td>{r.points}点</td><td>{r.hitRaces}/{r.racesN}{unit}</td><td>{r.racesN ? pct(r.hitRaces / r.racesN) : "–"}</td><td>{yen(r.ret)}</td>
    <td className={r.points && r.ret >= r.points * 100 ? "strong" : ""}>{r.points ? pct(r.ret / (r.points * 100)) : "–"}</td></tr>;
  return <div className="check-summary bet-summary">
    <p className="check-summary-label">{label} 買い方の成績<span>{rs.length}レース</span></p>
    <div className="bet-summary-toolbar">
      <div className="sort-toggle" role="group" aria-label="買い目の選び方">
        {hasHigh && <button type="button" className={mode === "high" ? "active" : ""} onClick={() => setMode("high")}>確率が高い</button>}
        <button type="button" className={mode === "prob" ? "active" : ""} onClick={() => setMode("prob")}>確率順</button>
        <button type="button" className={mode === "ev" ? "active" : ""} onClick={() => setMode("ev")}>期待値順</button>
      </div>
      <div className="sort-toggle" role="group" aria-label="対象レース">
        <button type="button" className={skip ? "active" : ""} aria-pressed={skip} onClick={() => setSkip(!skip)}>新馬を除く</button>
      </div>
    </div>
    <section className="bet-result-section">
      <h4 className="bet-result-heading">印から作る買い目</h4>
      <div className="bet-table-wrap">
        <table className="check-table bet-stats primary-bet-stats">
          <thead><tr><th>券種</th><th>点数</th><th>的中レース数</th><th>的中率</th><th>金額</th><th>回収率</th></tr></thead>
          <tbody>{rows.map((r) => line(r, ""))}
            <tr className="total"><th>合計</th><td>{total.points}点</td><td>–</td><td>–</td><td>{yen(total.ret)}</td><td>{total.points ? pct(total.ret / (total.points * 100)) : "–"}</td></tr></tbody>
        </table>
      </div>
    </section>
    <section className="bet-result-section">
      <h4 className="bet-result-heading">☆の買い目</h4>
      <div className="bet-table-wrap compact-bet-table-wrap">
        <table className="check-table bet-stats star-bet-stats">
          <thead><tr><th>券種</th><th>購入点数</th><th>的中点数</th><th>的中率</th><th>回収率</th></tr></thead>
          <tbody>{stars.map((r) => <tr key={r.label}>
            <th>{r.label}</th><td>{r.points}点</td><td>{r.hitRaces}点</td>
            <td>{r.points ? pct(r.hitRaces / r.points) : "–"}</td>
            <td className={r.points && r.ret >= r.points * 100 ? "strong" : ""}>{r.points ? pct(r.ret / (r.points * 100)) : "–"}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </section>
    <section className="bet-result-section">
      <h4 className="bet-result-heading">AI印別の成績</h4>
      <div className="bet-table-wrap compact-bet-table-wrap">
        <table className="check-table bet-stats mark-bet-stats">
          <thead><tr><th>AI印</th><th>頭数</th><th>勝率</th><th>3着内率</th><th>単勝回収率</th><th>複勝回収率</th></tr></thead>
          <tbody>{markStats(rs).map((r) => <tr key={r.m}><th>{r.m}</th><td>{r.n}頭</td>
            <td>{pct(r.win)}</td><td>{pct(r.in3)}</td><td>{pct(r.winRoi)}</td><td>{pct(r.placeRoi)}</td></tr>)}</tbody>
        </table>
      </div>
      <p className="check-note">2026-12-06 から印の意味を変えた（◎○▲＝AIの勝率1・2・3位）。この表は新しい印を付けた日だけ。買い目の表は前の印の日も含む</p>
    </section>
    <p className="check-note">1点100円・確定の払戻。印と買い目は画面と同じ計算で、{basis === "pre" ? "発走5分前のオッズ（取れなかったレースは15分前）で決めた。12/16 より前は馬連・3連複のオッズを取っていないので、その部分だけ画面と少し違う。"
      : "オッズは確定オッズで決めた（レース前に見た印・買い目と違うことがある）。"}
      期待値順も同じオッズ。的中したレース＝その券種の買い目のどれかが当たったレースの割合。確率が高いは 12/12 の分から（重賞の「基準未満」の1点も含む）。馬連・3連複の確率は 12/20 の分までは前の計算（AIとオッズを混ぜる）、その後はオッズから</p>
  </div>;
}

const VENUE_ORDER = ["札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉"];
const pct = (x: number) => (Number.isNaN(x) ? "–" : `${(x * 100).toFixed(1)}%`);
const fmtDate = (d: string) => {
  const [y, m, dd] = d.split("-").map(Number);
  return `${m}/${dd}（${"日月火水木金土"[new Date(Date.UTC(y, m - 1, dd)).getUTCDay()]}）`;
};

function stats(races: RaceDetail[]) {
  const n = races.length;
  const top1 = races.map((r) => r.ai_top3[0]);
  const withOdds = top1.every((h) => h.odds != null);
  return {
    n,
    ai3: n ? races.reduce((s, r) => s + r.ai_hits, 0) / (3 * n) : NaN,
    pop3: n ? races.reduce((s, r) => s + r.pop_hits, 0) / (3 * n) : NaN,
    win: n ? top1.filter((h) => h.finish === 1).length / n : NaN,
    in3: n ? top1.filter((h) => h.finish !== null && h.finish <= 3).length / n : NaN,
    roi: n && withOdds ? top1.reduce((s, h) => s + (h.finish === 1 ? h.odds! : 0), 0) / n : NaN,
  };
}

function Summary({ races, label }: { races: RaceDetail[]; label: string }) {
  const s = stats(races);
  return <div className="check-summary">
    <p className="check-summary-label">{label}<span>{s.n}レース</span></p>
    <div className="check-summary-grid">
      <div><small>AI 3位以内の馬が<br />3着以内に来た割合</small><b>{pct(s.ai3)}</b><em>人気順なら {pct(s.pop3)}</em></div>
      <div><small>AI 1位の馬が<br />1着になった割合</small><b>{pct(s.win)}</b><em>3着以内 {pct(s.in3)}</em></div>
      <div><small>AI 1位の単勝を<br />買った回収率</small><b>{pct(s.roi)}</b><em>確定オッズ</em></div>
    </div>
  </div>;
}

type Row = { umaban: number; horse: string; mark: string | null; aiRank: number | null; finish: number | null; pop: number | null; label: "的中" | "外れ" | "見逃し" };

/** AI 予想の上位3頭と、実際の1〜3着をまとめた行（着順の順。AI が3位以内に入れたが4着以下の馬は後ろ）. */
function rowsOf(race: RaceDetail, betRace?: BetRace): Row[] {
  const markByHorse = new Map((betRace?.marks ?? []).map((h) => [h.n, h.mark]));
  const rows = new Map<number, Row>();
  race.ai_top3.forEach((h, i) => {
    const hit = h.finish !== null && h.finish <= 3;
    rows.set(h.umaban, { umaban: h.umaban, horse: h.horse, mark: markByHorse.get(h.umaban) ?? null, aiRank: i + 1, finish: h.finish, pop: h.pop, label: hit ? "的中" : "外れ" });
  });
  race.result_top3.forEach((h, i) => {
    if (!rows.has(h.umaban)) rows.set(h.umaban, { umaban: h.umaban, horse: h.horse, mark: markByHorse.get(h.umaban) ?? null, aiRank: h.ai_rank ?? null, finish: h.finish ?? i + 1, pop: h.pop, label: "見逃し" });
  });
  return [...rows.values()].sort((a, b) => (a.finish ?? 99) - (b.finish ?? 99));
}

const MODE_LABEL: Record<BetMode, string> = { high: "確率が高い", prob: "確率順", ev: "期待値順" };

/** そのレースの買い目1点ずつの的中・外れと払戻（data/ml/day_bets。1点100円・確定の払戻）. */
function RaceBets({ bets, basis }: { bets: BetRace; basis: Basis }) {
  const modes = (["high", "prob", "ev"] as BetMode[]).filter((m) => bets.bets[m]);
  const [mode, setMode] = useState<BetMode>(modes[0]);
  const lists = bets.bets[mode] ?? {};
  const rows = BET_TYPES.map((t) => ({ t, ts: lists[t] ?? [] }));
  const stars = bets.stars ?? [];
  const all = [...rows.flatMap((r) => r.ts), ...stars];
  const ret = all.reduce((s, x) => s + x.pay, 0);
  const hitN = all.filter((x) => x.hit).length;
  if (!bets.payouts_ok) return <p className="check-note">払戻が取れていないので、買い目の当たり外れは出せない。</p>;
  return <details className="race-bets">
    <summary>買い目の当たり外れ <b className={hitN ? "strong" : ""}>{hitN}点的中</b>／{all.length}点・払戻 {yen(ret)}（{MODE_LABEL[mode]}・☆の買い目を含む）</summary>
    <div className="sort-toggle" role="group" aria-label="買い目の選び方">
      {modes.map((m) => <button key={m} type="button" className={mode === m ? "active" : ""} onClick={() => setMode(m)}>{MODE_LABEL[m]}</button>)}
    </div>
    <table className="check-table race-bet-table">
      <thead><tr><th>券種</th><th>買い目</th><th>確率</th><th>判定</th><th>払戻</th></tr></thead>
      <tbody>
        {rows.map(({ t, ts }) => ts.length === 0
          ? <tr key={t}><th>{t}</th><td colSpan={4} className="muted">{mode === "high" ? "該当なし" : "なし"}</td></tr>
          : ts.map((x, i) => <tr key={t + x.key} className={x.hit ? "row-的中" : ""}>
            {i === 0 && <th rowSpan={ts.length}>{t}</th>}
            <td>{x.key}<small>{x.marks.join("")}{x.below ? "・基準未満" : ""}</small></td>
            <td>{(x.prob * 100).toFixed(1)}%</td>
            <td><span className={"check-label " + (x.hit ? "的中" : "外れ")}>{x.hit ? "的中" : "外れ"}</span></td>
            <td className={x.hit ? "strong" : ""}>{x.hit ? yen(x.pay) : "–"}</td>
          </tr>))}
        {stars.map((x) => <tr key={x.kind + x.key} className={x.hit ? "row-的中" : ""}>
          <th>{x.kind.replace("☆", " ☆")}</th><td>{x.key}</td><td>–</td>
          <td><span className={"check-label " + (x.hit ? "的中" : "外れ")}>{x.hit ? "的中" : "外れ"}</span></td>
          <td className={x.hit ? "strong" : ""}>{x.hit ? yen(x.pay) : "–"}</td>
        </tr>)}
      </tbody>
    </table>
    <p className="check-note">1点100円・確定の払戻。{basis === "pre" && bets.pre ? `買い目は発走前のオッズ（${bets.pre.source === "actions-5" ? "5分前" : "15分前"}、${bets.pre.at.slice(11, 16)}）で決めた${bets.pre.has_combo ? "" : "。馬連・3連複のオッズはなかったので、その部分は画面と少し違うことがある"}。`
      : "買い目は確定オッズで決めたので、レース前に見た買い目と違うことがある（☆・消はオッズで変わる）。"}</p>
  </details>;
}

function RaceCard({ race, bets, basis }: { race: RaceDetail; bets?: BetRace; basis: Basis }) {
  const shown = bets && (byBasis([bets], basis)[0] ?? bets); // AI印も買い目と同じオッズの時点で
  return <article className="check-race">
    <header>
      <b>{race.race_no}R</b> {race.race_name}
      <small>{race.course}{race.going ? `・${race.going}` : ""}</small>
      <span className={`check-score s${race.ai_hits}`}>{race.ai_hits}/3 的中</span>
    </header>
    <table className="check-table">
      <thead><tr><th>馬番・馬名</th><th>AI印</th><th>AI順位</th><th>実着順</th><th>判定</th></tr></thead>
      <tbody>{rowsOf(race, shown).map((r) => <tr key={r.umaban} className={"row-" + r.label}>
        <td><b className="check-num">{r.umaban}</b>{r.horse}{r.pop ? <small>{r.pop}人気</small> : null}</td>
        <td className="strong">{r.mark ?? "–"}</td>
        <td className={r.aiRank !== null && r.aiRank <= 3 ? "strong" : ""}>{r.aiRank !== null ? `${r.aiRank}位` : "–"}</td>
        <td className={r.finish !== null && r.finish <= 3 ? "strong" : ""}>{r.finish !== null ? `${r.finish}着` : "中止"}</td>
        <td><span className={"check-label " + r.label}>{r.label}</span></td>
      </tr>)}</tbody>
    </table>
    {bets && (basis === "final" || bets.pre ? <RaceBets bets={shown!} basis={basis} />
      : <p className="check-note">このレースは発走前のオッズがないので、買い目の当たり外れは「確定オッズ」で見られる。</p>)}
  </article>;
}

export default function ResultsView({ days, betDays = [], view = "daily" }: { days: Day[]; betDays?: BetDay[]; view?: "daily" | "cumulative" }) {
  const [date, setDate] = useState(days[0]?.date ?? "");
  const day = days.find((d) => d.date === date) ?? days[0];
  const venues = useMemo(() => [...new Set((day?.detail ?? []).map((r) => r.venue))]
    .sort((a, b) => VENUE_ORDER.indexOf(a) - VENUE_ORDER.indexOf(b)), [day]);
  const [venue, setVenue] = useState("");
  const v = venues.includes(venue) ? venue : venues[0] ?? "";
  const races = (day?.detail ?? []).filter((r) => r.venue === v).sort((a, b) => a.race_no - b.race_no);
  const all = days.flatMap((d) => d.detail);
  const betAll0 = betDays.flatMap((d) => d.races);
  const hasPre = betAll0.some((r) => r.pre);
  const [basis, setBasis] = useState<Basis>(hasPre ? "pre" : "final");
  const betAll = byBasis(betAll0, basis);
  const betDay = betDays.find((d) => d.date === day?.date);
  const betRaces = byBasis((betDay?.races ?? []).filter((r) => r.venue === v), basis);
  const basisToggle = hasPre && <div className="sort-toggle basis-toggle" role="group" aria-label="買い目を決めたオッズ">
    <button type="button" className={basis === "pre" ? "active" : ""} onClick={() => setBasis("pre")}>発走5分前のオッズ</button>
    <button type="button" className={basis === "final" ? "active" : ""} onClick={() => setBasis("final")}>確定オッズ</button>
  </div>;
  const betById = new Map((betDay?.races ?? []).map((r) => [r.race_id, r]));

  return <main className="shell check-page">
    <h1 className="check-title">{view === "cumulative" ? "累計成績" : "日別成績"}</h1>
    <p className="check-lead">AI上位3頭の着順と、実際の3着以内の馬を比較します。「的中」はAI上位予想が3着以内、「見逃し」はAI予想外で実際に3着以内に入った馬です。</p>
    {days.length === 0 ? <p className="notice">まだデータがない。</p> : view === "cumulative" ? <>
      <p className="check-lead">全開催日の成績を集計。</p>
      <Summary races={all} label="累計" />
      {basisToggle}
      {betAll.length > 0 && <BetSummary key={basis} races={betAll} label="累計" basis={basis} />}
    </> : <>
      <div className="date-tabs" role="tablist" aria-label="開催日">
        {days.map((d) => <button key={d.date} type="button" role="tab" aria-selected={d.date === day.date}
          className={d.date === day.date ? "date-tab active" : "date-tab"} onClick={() => setDate(d.date)}>{fmtDate(d.date)}</button>)}
      </div>
      <div className="venue-tabs" role="tablist" aria-label="競馬場">
        {venues.map((x) => <button key={x} type="button" role="tab" aria-selected={x === v}
          className={x === v ? "venue-tab active" : "venue-tab"} onClick={() => setVenue(x)}>{x}</button>)}
      </div>
      {day.drift && day.drift.length > 0 && <details className="check-drift">
        <summary>入力の見張り：学習データとずれが大きい項目 {day.drift.length}</summary>
        <p className="check-note">その日の全レースの入力を、学習データの直近1年と比べた（欠けの割合・平均）。不具合で入力がおかしくなっていないかの目安</p>
        <ul>{day.drift.slice(0, 20).map((x) => <li key={x.feature}><b>{x.feature}</b>（{x.flags.join("・")}）欠け {pct(x.missing_day)}（学習 {pct(x.missing_train)}）
          {x.mean_z != null ? `・平均のずれ ${x.mean_z}` : ""}</li>)}</ul>
      </details>}
      <Summary races={races} label={`${fmtDate(day.date)} ${v}`} />
      {(betDay?.races ?? []).length > 0 && basisToggle}
      {betRaces.length > 0 && <BetSummary key={basis} races={betRaces} label={`${fmtDate(day.date)} ${v}`} basis={basis} />}
      <div className="check-races">{races.map((r) => <RaceCard key={r.race_id + basis} race={r} bets={betById.get(r.race_id)} basis={basis} />)}</div>
    </>}
  </main>;
}
