import { NextResponse } from "next/server";
import { computeOddsMoves, ODDS_MOVE_RULES } from "@/app/lib/oddsMove";

export const runtime = "nodejs";

// 人気の急な変化（2026-12-01）。Supabase の odds_snapshots を1レース1回の問い合わせでまとめて読む（単勝の列だけ）。
// 発売前の予想オッズ（status "yoso"）は比べない。読めないとき・環境変数がないときは空で返す（画面は何も出さない）。
// レース詳細の API とは別にしてあるので、レース詳細の表示は待たせない
export async function GET(_request: Request, { params }: { params: Promise<{ raceId: string }> }) {
  const { raceId } = await params;
  const empty = (reason: string) => NextResponse.json({ ok: false, reason, moves: {} }, { headers: { "Cache-Control": "no-store" } });
  if (!/^\d{12}$/.test(raceId)) return empty("invalid race id");
  const url = process.env.SUPABASE_URL?.trim().replace(/\/+$/, "").replace(/\/rest\/v1$/, "");
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY?.trim();
  if (!url || !key) return empty("no supabase");
  const headers: Record<string, string> = { apikey: key, ...(key.startsWith("eyJ") ? { Authorization: `Bearer ${key}` } : {}) };
  const q = `${url}/rest/v1/odds_snapshots?select=fetched_at,fetched_at_jst,source,win`
    + `&race_id=eq.${raceId}&or=(status.is.null,status.neq.yoso)&order=fetched_at.asc`;
  try {
    const res = await fetch(q, { headers, cache: "no-store", signal: AbortSignal.timeout(3000) });
    if (!res.ok) return empty("HTTP " + res.status);
    const rows = await res.json();
    return NextResponse.json({ ok: true, rows: rows.length, rules: ODDS_MOVE_RULES, moves: computeOddsMoves(rows) },
      { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    return empty(error instanceof Error ? error.message : "error");
  }
}
