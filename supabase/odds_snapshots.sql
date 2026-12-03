-- オッズを取った時刻と値（2026-11-30、第三者レビューの指示2）。/api/odds/[raceId] が取るたびに1行足す。
-- 確定オッズではなく「買う時点のオッズ」で☆・消・▲と期待値順の買い目を決め直して検証するため。
-- 容量の目安：1行 約20KB（3連単なし。jsonb は圧縮されるのでもう少し小さい）。1日 36レース×3回で約2MB、1年 約200MB
-- Supabase の SQL Editor で1回だけ実行する。アプリは環境変数 SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY があるときだけ保存する
create table if not exists odds_snapshots (
  id bigserial primary key,
  race_id text not null,                       -- netkeiba のレースID（12けた）
  fetched_at timestamptz not null,             -- 取った時刻（画面では日本時間で出す）
  fetched_at_jst text not null,                -- 同じ時刻の日本時間の表記（例 2026-11-29 15:30:12）
  official_time text,                          -- netkeiba の集計時刻（日本時間）
  status text,                                 -- netkeiba の status（"yoso" は発売前の予想オッズ、"middle" は発売中、"result" は確定）
  source text not null default 'app',          -- app（画面で取得）／actions（発走前に自動で取る案）
  win jsonb, place jsonb, umaren jsonb, wide jsonb, trio jsonb, trifecta jsonb  -- 馬番のキー → {min, max}
);
create index if not exists odds_snapshots_race on odds_snapshots (race_id, fetched_at);
-- 書き込みはサーバー（service_role）だけ。画面から直接は読み書きしない
alter table odds_snapshots enable row level security;
