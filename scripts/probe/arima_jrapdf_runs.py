"""有馬記念2026のゴリアットの海外の走を、JRA の外国馬プロフィール PDF の値に置き換える（調べもの用）.
出典：https://www.jra.go.jp/news/gaikokuba/2026/pdf/arima01_s.pdf"""
import json
p='data/ml/probe/arima_extra_runs.json'
d=json.load(open(p)); k=[x for x in d if 'ゴリアット' in x][0]
# JRA の外国馬プロフィール PDF（2026-12-18 現在）：日付 → (頭数, 着順, 勝ち馬とのタイム差, 通過)
J={'2026-09-27':(7,1,0,[1,1,1,1]),'2026-07-25':(9,5,1.8,[7,7,8,7]),'2026-06-20':(12,3,.3,[11,11,11,6]),'2026-05-31':(6,1,0,[5,5,4,3]),
'2026-02-14':(7,2,0,None),'2025-12-14':(11,3,.2,None),'2025-11-01':(14,11,1.5,None),'2025-09-07':(6,1,0,None),'2025-08-16':(4,2,0,None),
'2025-06-29':(5,5,6.6,None),'2025-06-08':(7,1,0,None),'2025-04-27':(11,9,1.1,None),'2024-10-20':(6,1,0,None),'2024-07-27':(9,1,0,None),
'2024-06-22':(9,2,.7,None),'2024-06-02':(7,4,.5,None),'2024-05-05':(5,1,0,None),'2024-04-14':(5,2,.3,None),'2023-09-03':(7,4,.6,None),
'2023-07-29':(6,1,0,None),'2023-06-30':(7,1,0,None),'2023-05-23':(5,1,0,None)}
assert {r['date'] for r in d[k]}==set(J)
for r in d[k]:
    n,f,t,pos=J[r['date']]; new={'field':n,'finish':f,'time_diff':t}
    if pos: new|={'pos_first':pos[0],'pos_last':pos[-1]}
    ch={a:(r[a],b) for a,b in new.items() if r[a]!=b}
    if ch: print(r['date'],ch)
    r.update(new)
json.dump(d,open('data/ml/probe/arima_extra_runs_jrapdf.json','w'),ensure_ascii=False)
import math
c=json.load(open('data/overseas/impute.json'))['coef']['0']
for r in d[k]:
    z=[1,math.log(max(r['prize'],100)),min(r['time_diff'],3.0),math.log(r['field'])]
    for a in('ab','tidx'):
        v=round(sum(x*y for x,y in zip(c[a],z)),4)
        if abs(v-r[a])>1e-3: print(r['date'],a,r[a],'→',v); r[a]=v
json.dump(d,open('data/ml/probe/arima_extra_runs_jrapdf.json','w'),ensure_ascii=False)
