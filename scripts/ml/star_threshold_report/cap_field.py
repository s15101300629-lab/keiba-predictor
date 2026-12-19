import pandas as pd, numpy as np, pickle
exec(open('by_threshold.py').read().split('rng=')[0].replace("print","(lambda *a,**k:None)"))
c=pd.read_pickle('/tmp/star_threshold_c.pkl'); nr=pickle.load(open('/tmp/star_threshold_nr.pkl','rb'))
rng=np.random.default_rng(0)
def summ(s,y):
    n=len(s); gp=s.groupby('race_id'); ret=gp.place_ret.sum().values; bs=gp.base.sum().values; cnt=gp.size().values
    d=[]
    for _ in range(500):
        i=rng.choice(len(ret),len(ret)); d.append(ret[i].sum()/(100*cnt[i].sum())-bs[i].sum()/cnt[i].sum())
    return f"n{n} {n/nr[y]:.2f}頭 3着内{s.top3.mean()*100:.1f}% 複{s.place_ret.sum()/n:.1f}%(基準{s.base.mean()*100:.1f}) 差{(s.place_ret.sum()/(100*n)-s.base.mean())*100:+.1f}[{np.percentile(d,2.5)*100:+.1f},{np.percentile(d,97.5)*100:+.1f}]"
s=c[c.star>=1.2].copy()
s['rk']=s.groupby('race_id').star.rank(ascending=False,method='first')
s['k']=s.groupby('race_id').star.transform('size')
print("== 上限（倍率の高い順にk頭まで）")
for k in [1,2,3,99]:
    print(k," | ".join(f"{y}: "+summ(s[(s.year==y)&(s.rk<=k)],y) for y in [2024,2025,2026]))
print("== 外れた分（上限2で外れる馬＝3頭目以降）")
print(" | ".join(f"{y}: "+summ(s[(s.year==y)&(s.rk>2)],y) for y in [2024,2025,2026]))
print("== そのレースの☆の数ごと（全☆）")
for lo,hi in [(1,1),(2,2),(3,3),(4,99)]:
    print(lo,hi," | ".join(f"{y}: "+summ(s[(s.year==y)&(s.k>=lo)&(s.k<=hi)],y) for y in [2024,2025,2026]))
print("== 頭数ごと（全☆）")
c['fb']=pd.cut(c.field,[0,12,15,18],labels=['〜12','13〜15','16〜18'])
s['fb']=pd.cut(s.field,[0,12,15,18],labels=['〜12','13〜15','16〜18'])
for b in ['〜12','13〜15','16〜18']:
    print(b," | ".join(f"{y}: "+summ(s[(s.year==y)&(s.fb==b)],y) for y in [2024,2025,2026]))
# races per field bucket and ☆ per race
print("== 頭数ごとの1レースの☆")
for y in [2024,2025,2026]:
    sub=c[c.year==y]; rf=sub.groupby('race_id').field.first(); 
    allr=pd.Series(dtype=float)
    out=[]
    for b,(lo,hi) in {'〜12':(0,12),'13〜15':(13,15),'16〜18':(16,18)}.items():
        rs=rf[(rf>=lo)&(rf<=hi)].index; st=s[(s.year==y)&s.race_id.isin(rs)]
        out.append(f"{b}: {len(rs)}レース {len(st)/len(rs):.2f}頭 4頭以上{(st.groupby('race_id').size()>=4).sum()/len(rs)*100:.1f}%")
    print(y," / ".join(out))
print("== 頭数で基準を変える（16頭以上だけ基準 t）")
for t in [1.2,1.25,1.3,1.4]:
    m=(s.field<16)|(s.star>=t)
    print(t," | ".join(f"{y}: "+summ(s[(s.year==y)&m],y) for y in [2024,2025,2026]))
