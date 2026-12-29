// 東京大賞典 2026（大井 ダ2000）：アプリのレース詳細 API（作業用の写し probe_route.ts）に、手で作った出馬表を渡して予測する（調べもの用）
//   NODE_USE_ENV_PROXY=1 npx tsx scripts/probe/tokyo_daishoten.ts 出馬表.json 出力.json [馬場]
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";

const [, , entriesPath, outPath, going = "良"] = process.argv;
const CACHE = process.env.PROBE_CACHE ?? "/tmp/nkcache";
const entries = JSON.parse(readFileSync(entriesPath, "utf8")) as string[][];
const th = ["枠", "馬番", "馬名", "性齢", "斤量", "騎手", "厩舎", "馬体重", "人気"].map((x) => `<th>${x}</th>`).join("");
const tr = entries.map(([w, n, name, id, sa, kg, j, t, bw = ""]) =>
  `<tr><td>${w}</td><td>${n}</td><td><a href="/horse/${id}/">${name}</a></td><td>${sa}</td><td>${kg}</td><td>${j}</td><td>${t}</td><td>${bw}</td><td></td></tr>`).join("");
const page = `<html><head><meta charset="utf-8"><title>東京大賞典(GI) 出馬表 | 2026年12月29日 大井9R</title></head><body><h1>東京大賞典(GI)</h1>
<div class="RaceData01">15:40発走 / ダ2000m (右 外)</div><div class="RaceData02">1回 大井 1日目 サラ系3歳以上 オープン 本賞金:10000,3500,2000,1000,500万円</div>
<table><tr>${th}</tr>${tr}</table></body></html>`;
const real = globalThis.fetch;
let queue: Promise<unknown> = Promise.resolve();
const log: string[] = [];
globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const url = String(input);
  const html = (b: string | Buffer, status = 200) => new Response(b as BodyInit, { status, headers: { "content-type": "text/html" } });
  if (url.includes("/race/shutuba.html")) return html(page);
  if (url.includes("race.netkeiba.com") || url.includes("jra.go.jp")) return html("", 404); // 調教・JRA の馬場は、このレースにはない
  const f = `${CACHE}/${createHash("md5").update(url).digest("hex")}`;
  if (existsSync(f)) return html(readFileSync(f));
  const run = queue.then(async () => {
    const r = await real(url, { headers: init?.headers });
    const b = Buffer.from(await r.arrayBuffer());
    log.push(`${r.status} ${url}`);
    if (r.ok) writeFileSync(f, b);
    await new Promise((ok) => setTimeout(ok, 2000));
    return html(b, r.status);
  });
  queue = run.catch(() => null);
  return run;
}) as typeof fetch;

(async () => {
  // eslint-disable-next-line @typescript-eslint/ban-ts-comment
  // @ts-ignore
  const { GET } = await import("../../app/api/races/[raceId]/probe_route");
  const res = await GET(new Request(`http://x/api/races/202644122909?going=${encodeURIComponent(going)}`), { params: Promise.resolve({ raceId: "202644122909" }) });
  const d = await res.json();
  writeFileSync(outPath, JSON.stringify(d));
  console.log(log.join("\n"), d.warnings, d.error ?? "", JSON.stringify(d.raceConditions), d.ml?.featureCount);
})();
