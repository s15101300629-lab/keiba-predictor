import pandas as pd, numpy as np
c=pd.read_csv('../../data/ml/star_threshold/cand.csv.gz',dtype={'race_id':str})
p=pd.read_csv('../../data/ml/star_threshold/pool.csv.gz',dtype={'race_id':str})
dates=c.groupby('race_id').date.first()
c=c[c.date<'2026-12-07']; 
p['date']=p.race_id.map(dates)
# pool: races with no cand have no date; keep all pool rows except races known in holdout
p=p[~(p.date>='2026-12-07')]
rng=np.random.default_rng(0)
base={}
for y,g in p.groupby('year'):
    edges=np.quantile(g.mkt_cal,np.linspace(0,1,21)[1:-1]); b=np.searchsorted(edges,g.mkt_cal)
    roi=np.array([g.place_ret[b==k].sum()/(100*max(1,(b==k).sum())) for k in range(20)])
    base[y]=(edges,roi)
c['base']=0.0
for y in base:
    m=c.year==y; e,r=base[y]; c.loc[m,'base']=r[np.searchsorted(e,c.loc[m,'mkt_cal'])]
nr=p.groupby('year').race_id.nunique()
def summ(s,y):
    n=len(s)
    if n==0: return None
    races=s.race_id.unique(); 
    gp=s.groupby('race_id'); ret=gp.place_ret.sum(); bs=gp.base.sum(); cnt=gp.size()
    diffs=[]
    for _ in range(500):
        idx=rng.choice(len(ret),len(ret)); R=ret.values[idx].sum(); N=cnt.values[idx].sum(); B=bs.values[idx].sum()
        diffs.append(R/(100*N)-B/N)
    return dict(n=n,per=n/nr[y],top3=s.top3.mean(),roi=s.place_ret.sum()/(100*n),base=s.base.mean(),diff=s.place_ret.sum()/(100*n)-s.base.mean(),lo=np.percentile(diffs,2.5),hi=np.percentile(diffs,97.5),winroi=s.win_ret.sum()/(100*n))
import sys
print("== 基準値ごと（以上）")
for t in [1.0,1.1,1.2,1.3,1.4,1.5,1.6]:
    row=[]
    for y in [2024,2025,2026]:
        r=summ(c[(c.year==y)&(c.star>=t)],y)
        row.append(f"{y}: n{r['n']} {r['per']:.2f}頭 3着内{r['top3']*100:.1f}% 複{r['roi']*100:.1f}%(基準{r['base']*100:.1f}) 差{r['diff']*100:+.1f}[{r['lo']*100:+.1f},{r['hi']*100:+.1f}] 単{r['winroi']*100:.0f}%" if r else f"{y}: 0")
    print(t, " | ".join(row))
print("== 帯ごと")
for lo,hi in [(1.0,1.1),(1.1,1.2),(1.2,1.3),(1.3,1.4),(1.4,9)]:
    row=[]
    for y in [2024,2025,2026]:
        r=summ(c[(c.year==y)&(c.star>=lo)&(c.star<hi)],y)
        row.append(f"{y}: n{r['n']} 複{r['roi']*100:.1f}%(基準{r['base']*100:.1f}) 差{r['diff']*100:+.1f}[{r['lo']*100:+.1f},{r['hi']*100:+.1f}]")
    print(lo,hi," | ".join(row))
c.to_pickle('/tmp/star_threshold_c.pkl'); 
import pickle; pickle.dump(nr,open('/tmp/star_threshold_nr.pkl','wb'))
