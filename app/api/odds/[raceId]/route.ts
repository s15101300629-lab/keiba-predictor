import { after, NextResponse } from "next/server";

export const runtime = "nodejs";

// netkeiba のオッズ（race.netkeiba.com/api/api_get_jra_odds.html）を券種ごとに取り、
// 「馬番を並べたキー → オッズ（幅があるものは下限・上限）」にそろえて返す。
// 券種の番号：1=単勝・複勝, 4=馬連, 5=ワイド, 7=3連複, 8=3連単
const TYPES: Record<string, number> = { win: 1, umaren: 4, wide: 5, trio: 7, trifecta: 8 };
const ODDS_URL = (raceId: string, type: number) =>
  `https://race.netkeiba.com/api/api_get_jra_odds.html?race_id=${raceId}&type=${type}&action=update`;

type Odds = { min: number; max: number | null };
export type OddsResponse = {
  ok: boolean; raceId: string; fetchedAt: string; officialTime: string | null;
  win: Record<string, Odds>; place: Record<string, Odds>; umaren: Record<string, Odds>;
  wide: Record<string, Odds>; trio: Record<string, Odds>; trifecta: Record<string, Odds>;
  errors: string[];
  // netkeiba の status。"yoso" は発売前の予想オッズ（netkeiba の予想で、実際のオッズではない）
  status: string | null;
};

const num = (v: unknown) => {
  const n = typeof v === "number" ? v : Number(String(v ?? "").replace(/,/g, ""));
  return Number.isFinite(n) && n > 0 ? n : null;
};

// 2桁ずつの馬番キー（"0102" など）→ "1-2"（そろえて扱いやすくする）。
// 単勝・複勝は1頭の馬番。発売前の予想オッズ（status "yoso"）は "1"・"15" のように0で埋めない（2026-11-25 に気づいた。前は1〜9番を捨てていた）
function normKey(key: string): string | null {
  if (!/^\d+$/.test(key)) return null;
  if (key.length <= 2) return String(Number(key));
  if (key.length % 2 !== 0) return null;
  return (key.match(/\d\d/g) ?? []).map((x) => String(Number(x))).join("-");
}

function parseTable(table: unknown): Record<string, Odds> {
  const out: Record<string, Odds> = {};
  if (!table || typeof table !== "object") return out;
  for (const [rawKey, value] of Object.entries(table as Record<string, unknown>)) {
    const key = normKey(rawKey);
    if (!key) continue;
    const arr = Array.isArray(value) ? value : [value];
    const min = num(arr[0]);
    if (min === null) continue;
    out[key] = { min, max: num(arr[1]) };
  }
  return out;
}

async function fetchType(raceId: string, type: number) {
  const res = await fetch(ODDS_URL(raceId, type), {
    cache: "no-store", headers: { "User-Agent": "Mozilla/5.0", Accept: "application/json" },
    signal: AbortSignal.timeout(10000),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const json = await res.json() as { status?: string; data?: { official_datetime?: string; odds?: Record<string, unknown> } };
  return json;
}

export async function GET(_request: Request, { params }: { params: Promise<{ raceId: string }> }) {
  const { raceId } = await params;
  if (!/^\d{12}$/.test(raceId)) return NextResponse.json({ ok: false, error: "invalid race id" }, { status: 400 });
  const result: OddsResponse = {
    ok: false, raceId, fetchedAt: new Date().toISOString(), officialTime: null,
    win: {}, place: {}, umaren: {}, wide: {}, trio: {}, trifecta: {}, errors: [], status: null,
  };
  await Promise.all(Object.entries(TYPES).map(async ([name, type]) => {
    try {
      const json = await fetchType(raceId, type);
      const odds = json.data?.odds ?? {};
      if (type === 1) {
        // 集計時刻は単勝・複勝のものを使う（券種ごとに少しずれることがあるため）
        result.officialTime = json.data?.official_datetime ?? result.officialTime;
        result.status = json.status ?? null;
        result.win = parseTable(odds["1"]);
        result.place = parseTable(odds["2"]);
      } else {
        result.officialTime ??= json.data?.official_datetime ?? null;
        (result as unknown as Record<string, Record<string, Odds>>)[name] = parseTable(odds[String(type)]);
      }
    } catch (error) {
      result.errors.push(`${name}: ${error instanceof Error ? error.message : "error"}`);
    }
  }));
  result.ok = Object.keys(result.win).length > 0;
  if (result.ok) after(() => saveSnapshot(result));
  return NextResponse.json(result, { status: result.ok ? 200 : 502, headers: { "Cache-Control": "no-store" } });
}

// 取ったオッズを Supabase の odds_snapshots に1行足す（2026-11-30、指示2。表は supabase/odds_snapshots.sql）。
// 画面を待たせないように、返したあとに保存する（after）。環境変数がなければ何もしない。失敗してもオッズの表示には影響しない
// 容量（無料枠 500MB）のため：3連単は入れない（1回 約90KB。ほかの券種は合わせて約20KB）。SUPABASE_ODDS_TRIFECTA=1 で入れる。
// 同じレース・同じ集計時刻（official_time）の行がもうあれば足さない（何度押しても同じオッズは1行）
async function saveSnapshot(r: OddsResponse) {
  // 貼り付けた値の前後の空白・改行は取る。新しい形の鍵（sb_secret_…）は JWT ではないので apikey だけで送る（Authorization は JWT 形式の古い service_role のときだけ）
  const url = process.env.SUPABASE_URL?.trim().replace(/\/+$/, "").replace(/\/rest\/v1$/, ""); // Data API の画面の「…/rest/v1」の形で入れてもよい
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY?.trim();
  if (!url || !key) { console.error("[odds_snapshots] 環境変数 SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY がない"); return; }
  const headers: Record<string, string> = { apikey: key, ...(key.startsWith("eyJ") ? { Authorization: `Bearer ${key}` } : {}) };
  if (r.officialTime) {
    try {
      const q = `${url}/rest/v1/odds_snapshots?select=id&race_id=eq.${r.raceId}&official_time=eq.${encodeURIComponent(r.officialTime)}&limit=1`;
      const res = await fetch(q, { headers, signal: AbortSignal.timeout(5000) });
      if (res.ok && ((await res.json()) as unknown[]).length > 0) return;
    } catch { /* 確かめられなければ足す */ }
  }
  const jst = new Date(new Date(r.fetchedAt).getTime() + 9 * 3600_000).toISOString().replace("T", " ").slice(0, 19);
  try {
    const res = await fetch(`${url}/rest/v1/odds_snapshots`, {
      method: "POST",
      headers: { ...headers, "Content-Type": "application/json", Prefer: "return=minimal" },
      body: JSON.stringify({
        race_id: r.raceId, fetched_at: r.fetchedAt, fetched_at_jst: jst, official_time: r.officialTime, status: r.status, source: "app",
        win: r.win, place: r.place, umaren: r.umaren, wide: r.wide, trio: r.trio,
        trifecta: process.env.SUPABASE_ODDS_TRIFECTA === "1" ? r.trifecta : null,
      }),
      signal: AbortSignal.timeout(10000),
    });
    if (!res.ok) console.error("[odds_snapshots]", res.status, (await res.text()).slice(0, 200));
    else console.log("[odds_snapshots] 保存", r.raceId, jst);
  } catch (error) {
    console.error("[odds_snapshots]", error instanceof Error ? error.message : error);
  }
}
