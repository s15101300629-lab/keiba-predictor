import { NextResponse } from "next/server";
import { parseGrade } from "@/app/lib/grade";

export const runtime = "nodejs";

const VENUES: Record<string, string> = {
  "01": "札幌",
  "02": "函館",
  "03": "福島",
  "04": "新潟",
  "05": "東京",
  "06": "中山",
  "07": "中京",
  "08": "京都",
  "09": "阪神",
  "10": "小倉",
};

type RaceItem = {
  raceId: string;
  raceDate: string;
  venue: string;
  raceNumber: number;
  raceTitle: string;
  startTime: string | null;
  course: string | null;
  runners: number | null;
  isMain: boolean;
  grade: string | null;
  labels: string[];
};

function decodeEntities(value: string) {
  return value
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;/gi, "'")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">");
}

function textOf(value: string) {
  return decodeEntities(value.replace(/<[^>]*>/g, " "))
    .replace(/\s+/g, " ")
    .trim();
}

function extractInner(html: string, className: string) {
  const escaped = className.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = html.match(
    new RegExp(`<([a-z0-9]+)\\b[^>]*class=["'][^"']*\\b${escaped}\\b[^"']*["'][^>]*>([\\s\\S]*?)<\\/\\1>`, "i")
  );
  return match?.[2] ?? "";
}

function parseRaces(html: string, raceDate: string): RaceItem[] {
  const races: RaceItem[] = [];
  const seen = new Set<string>();
  const itemRegex = /<li\b[^>]*class=["'][^"']*RaceList_DataItem[^"']*["'][^>]*>([\s\S]*?)<\/li>/gi;
  let itemMatch: RegExpExecArray | null;

  while ((itemMatch = itemRegex.exec(html)) !== null) {
    const item = itemMatch[1];
    const linkMatch = item.match(/<a\b([^>]*)>([\s\S]*?)<\/a>/i);
    if (!linkMatch) continue;

    const hrefMatch = linkMatch[1].match(/href=["']([^"']+)["']/i);
    const raceIdMatch = hrefMatch?.[1].match(/race_id=(\d{12})/);
    if (!raceIdMatch) continue;

    const raceId = raceIdMatch[1];
    if (seen.has(raceId)) continue;
    const venue = VENUES[raceId.slice(4, 6)];
    if (!venue) continue;

    const linkHtml = linkMatch[2];
    const raceNumberText = textOf(extractInner(linkHtml, "Race_Num")) || textOf(linkHtml);
    const raceNumberMatch = raceNumberText.match(/(\d{1,2})\s*R/i);
    if (!raceNumberMatch) continue;
    const raceNumber = Number(raceNumberMatch[1]);

    const title = textOf(extractInner(linkHtml, "ItemTitle")) || `${raceNumber}R`;
    const timeText = textOf(extractInner(linkHtml, "RaceList_Itemtime"));
    const courseText = textOf(extractInner(linkHtml, "RaceList_ItemLong"));
    const runnersText = textOf(extractInner(linkHtml, "RaceList_Itemnumber"));
    const timeMatch = timeText.match(/\d{1,2}:\d{2}/);
    const runnersMatch = runnersText.match(/(\d+)\s*頭/);
    const grade = parseGrade(`${title} ${textOf(item)}`);
    const isMain = raceNumber === 11;

    const labels: string[] = [];
    if (isMain) labels.push("メイン");
    if (grade) labels.push(`重賞 ${grade}`);

    seen.add(raceId);
    races.push({
      raceId,
      raceDate,
      venue,
      raceNumber,
      raceTitle: title,
      startTime: timeMatch?.[0] ?? null,
      course: courseText || null,
      runners: runnersMatch ? Number(runnersMatch[1]) : null,
      isMain,
      grade,
      labels,
    });
  }

  const venueOrder = ["札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉"];
  return races.sort((a, b) =>
    venueOrder.indexOf(a.venue) - venueOrder.indexOf(b.venue) ||
    a.raceDate.localeCompare(b.raceDate) ||
    a.raceNumber - b.raceNumber
  );
}

function getJstDate(offsetDays: number): string {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "Asia/Tokyo",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).formatToParts(new Date());
  const year = Number(parts.find((part) => part.type === "year")?.value);
  const month = Number(parts.find((part) => part.type === "month")?.value);
  const day = Number(parts.find((part) => part.type === "day")?.value);
  const date = new Date(Date.UTC(year, month - 1, day + offsetDays));
  return String(date.getUTCFullYear()) +
    String(date.getUTCMonth() + 1).padStart(2, "0") +
    String(date.getUTCDate()).padStart(2, "0");
}

// 近い日（8日以内）は出馬表・特別登録が後から増えるので、キャッシュを10分にする。先の日は1時間
const NEAR_DAYS = 8;
const NEAR_REVALIDATE_SEC = 600;
const FAR_REVALIDATE_SEC = 3600;

async function fetchRaceList(date: string, near: boolean): Promise<string> {
  const response = await fetch(
    "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=" + date,
    {
      next: { revalidate: near ? NEAR_REVALIDATE_SEC : FAR_REVALIDATE_SEC },
      headers: { Accept: "text/html" },
      signal: AbortSignal.timeout(10000),
    }
  );
  if (!response.ok) {
    throw new Error("開催一覧の取得に失敗しました（HTTP " + response.status + " / " + date + "）");
  }
  const buffer = await response.arrayBuffer();
  return new TextDecoder("utf-8").decode(new Uint8Array(buffer));
}

export async function GET() {
  try {
    // 日本時間の今日から当月末までを対象にする。過去の開催日は予想対象から除外する。
    const todayParts = new Intl.DateTimeFormat("en-US", {
      timeZone: "Asia/Tokyo",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).formatToParts(new Date());
    const year = Number(todayParts.find((part) => part.type === "year")?.value);
    const month = Number(todayParts.find((part) => part.type === "month")?.value);
    const day = Number(todayParts.find((part) => part.type === "day")?.value);
    const today = new Date(Date.UTC(year, month - 1, day));
    const lastDay = new Date(Date.UTC(year, month, 0)).getUTCDate();
    const dates = Array.from({ length: lastDay - day + 1 }, (_, offset) => {
      const date = new Date(today);
      date.setUTCDate(date.getUTCDate() + offset);
      return String(date.getUTCFullYear()) +
        String(date.getUTCMonth() + 1).padStart(2, "0") +
        String(date.getUTCDate()).padStart(2, "0");
    });

    // 1日分の失敗で全体を止めない（取れた日は出す）。全部失敗したときだけエラー
    const settled = await Promise.allSettled(dates.map((date, offset) => fetchRaceList(date, offset < NEAR_DAYS)));
    const failedDates = dates.filter((_, i) => settled[i].status === "rejected");
    if (failedDates.length === dates.length) {
      const first = settled[0];
      throw first.status === "rejected" && first.reason instanceof Error
        ? first.reason
        : new Error("開催一覧の取得に失敗しました");
    }
    const races = settled.flatMap((result, i) =>
      result.status === "fulfilled" ? parseRaces(result.value, dates[i]) : []);
    const raceDates = Array.from(new Set(races.map((race) => race.raceDate))).sort();

    return NextResponse.json(
      {
        ok: true,
        month: String(month).padStart(2, "0"),
        year,
        startDate: dates[0],
        endDate: dates[dates.length - 1],
        raceDates,
        raceCount: races.length,
        races,
        failedDates,
        filter: "日本時間の今日から当月末までに開催される日の全レース（isMain・grade でメイン・重賞が分かる）。",
      },
      {
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": "no-store",
        },
      }
    );
  } catch (error) {
    return NextResponse.json(
      {
        ok: false,
        error: error instanceof Error ? error.message : "Unknown error",
      },
      { status: 502 }
    );
  }
}
