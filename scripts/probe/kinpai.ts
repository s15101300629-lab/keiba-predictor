// 金杯 2027（枠順前）：レース詳細 API を直接呼ぶ。netkeiba は1本ずつ 2秒あけて取る（調べもの用）
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
const [, , raceId, going = "", drop = ""] = process.argv;
const real = globalThis.fetch;
let queue: Promise<unknown> = Promise.resolve();
const log: Record<string, number> = {};
globalThis.fetch = (async (input: any, init?: any) => {
  const url = String(input);
  const post = init?.method && init.method !== "GET";
  const f = `/tmp/nk/${createHash("md5").update(url + String(init?.body ?? "")).digest("hex")}`;
  const mk = (b: Buffer, s: number, ct: string) => new Response(new Uint8Array(b), { status: s, headers: { "content-type": ct } });
  const cut = (b: Buffer) => url.includes("/race/shutuba.html") && drop ? Buffer.from(b.toString("utf8").replace(/<tr[^>]*HorseList[\s\S]*?<\/tr>/g, (tr) => drop.split(",").some((id) => tr.includes("/horse/" + id)) ? "" : tr)) : b;
  const keep = url.includes("db."); // 出馬表・調教・JRA の馬場は毎回取り直す
  if (keep && existsSync(f)) { const m = JSON.parse(readFileSync(f + ".m", "utf8")); return mk(cut(readFileSync(f)), m.s, m.c); }
  const run = queue.then(async () => {
    const { signal, cache, next, ...rest } = init ?? {};
    const r = await real(url, rest);
    const b = Buffer.from(await r.arrayBuffer());
    const k = new URL(url).host + " " + r.status; log[k] = (log[k] ?? 0) + 1;
    if (!r.ok) console.error("NG", r.status, url, b.toString("latin1").replace(/\s+/g, " ").slice(0, 200));
    if (r.ok && keep) { writeFileSync(f, b); writeFileSync(f + ".m", JSON.stringify({ s: r.status, c: r.headers.get("content-type") })); }
    await new Promise((ok) => setTimeout(ok, url.includes("netkeiba") ? 2000 : 500));
    return mk(b, r.status, r.headers.get("content-type") ?? "text/html");
  });
  queue = run.catch(() => null);
  return run;
}) as typeof fetch;
AbortSignal.timeout = () => new AbortController().signal;
(async () => {
  const { GET } = await import("../../app/api/races/[raceId]/route");
  const res = await GET(new Request(`http://x/api/races/${raceId}${going ? "?going=" + encodeURIComponent(going) : ""}`), { params: Promise.resolve({ raceId }) });
  const d = await res.json();
  writeFileSync(`/tmp/api_${raceId}${drop ? "_cut" : ""}${going}.json`, JSON.stringify(d));
  console.log(log, d.ok, d.warnings, d.error ?? "", JSON.stringify(d.raceConditions));
  console.log(JSON.stringify(d.horses?.[0])?.slice(0, 4000));
})();
