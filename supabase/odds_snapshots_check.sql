-- 前日・当日朝のオッズが入ったかの確認（2026-12-01）。Supabase の SQL Editor で実行する。時刻は日本時間の列（fetched_at_jst）で見る
-- 日付は開催日に置き換える（例：前日の分は 2026-12-05 20:00 ごろに取る＝翌日 2026-12-06 のレース）

-- 1) source ごとの行数・レース数・取った時刻の幅（直近3日）
select source, count(*) as rows, count(distinct race_id) as races,
       min(fetched_at_jst) as first_jst, max(fetched_at_jst) as last_jst,
       string_agg(distinct coalesce(status, 'null'), ',') as statuses
from odds_snapshots
where fetched_at > now() - interval '3 days'
group by source order by source;

-- 2) actions-prev：前日発売で保存したレースと、馬連・ワイドが入っているか（件数は組み合わせの数）
select race_id, fetched_at_jst, status,
       (select count(*) from jsonb_object_keys(win)) as win_n,
       (select count(*) from jsonb_object_keys(coalesce(umaren, '{}'))) as umaren_n,
       (select count(*) from jsonb_object_keys(coalesce(wide, '{}'))) as wide_n
from odds_snapshots
where source = 'actions-prev' and fetched_at > now() - interval '3 days'
order by race_id;

-- 3) actions-morning：その日の全レースが入ったか（36レースの日なら 36）。status が yoso の行がないこと
select left(fetched_at_jst, 10) as day, count(distinct race_id) as races,
       count(*) filter (where status = 'yoso') as yoso_rows,
       min(fetched_at_jst) as first_jst, max(fetched_at_jst) as last_jst
from odds_snapshots
where source = 'actions-morning' and fetched_at > now() - interval '3 days'
group by 1 order by 1;
