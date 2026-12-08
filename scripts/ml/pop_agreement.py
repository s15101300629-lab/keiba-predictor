import numpy as np, json, glob, sys
from pathlib import Path
sys.path.insert(0,'scripts/ml')
d=np.load('data/ml/cache/dataset.npz'); names=[str(x) for x in d['features']]
date=d['date'].astype(str); keep=date<'2026-11-21'
rid=d['race_id'][keep].astype(str); y=d['label'][keep].astype(float); fin=d['finish'][keep]; pop=d['popularity'][keep]
um=d['X'][keep][:,names.index('umaban')].astype(int); year=np.array([s[:4] for s in date[keep]])
P=np.mean([np.load(f'data/ml/seed_compare/tune252/今_s{s}.npz')['pred'] for s in (1,2,3)],axis=0)
print(len(P),len(rid))
# odds
odds={}
for p in sorted(Path('data/jra-seiseki/json').glob('*/*.json')):
    for r in json.load(open(p))['races']:
        for h in r['results']:
            if h.get('umaban') and h.get('odds'): odds[(r['race_id'],int(h['umaban']))]=h['odds']
od=np.array([odds.get((r,u),np.nan) for r,u in zip(rid,um)])
res={}
order=np.argsort(rid,kind='stable'); b=np.flatnonzero(rid[order][1:]!=rid[order][:-1])+1
groups=np.split(order,b)
from scipy.stats import spearmanr
out={}
for yr in ('2024','2025','2026'):
    st=dict(n=0,top1_same=0,top3_overlap=0.0,sp=[],ai_only_n=0,ai_only_win=0,ai_only_t3=0,ai_only_roi=0.0,fav_win_same=0,fav_roi=0.0,fav_t3=0,fav_win=0)
    st2=dict(n=0,pop_win=0,pop_t3=0,pop_roi=0.0)
    for g in groups:
        if year[g[0]]!=yr or np.isnan(P[g]).any() or len(g)<5: continue
        pp=pop[g]; 
        if (pp==99).any(): continue
        ai=g[np.argsort(-P[g],kind='stable')]; pk=g[np.argsort(pop[g],kind='stable')]
        st['n']+=1
        st['top1_same']+= ai[0]==pk[0]
        st['top3_overlap']+=len(set(ai[:3])&set(pk[:3]))
        st['sp'].append(spearmanr(-P[g],pop[g])[0])
        if ai[0]!=pk[0]:
            st['ai_only_n']+=1
            a,f=ai[0],pk[0]
            st['ai_only_win']+= fin[a]==1; st['ai_only_t3']+= y[a]
            st['ai_only_roi']+= od[a] if fin[a]==1 else 0
            st['fav_win']+= fin[f]==1; st['fav_t3']+= y[f]; st['fav_roi']+= od[f] if fin[f]==1 else 0
    n=st['ai_only_n']
    out[yr]=dict(races=st['n'],top1_same=round(st['top1_same']/st['n'],3),top3_overlap=round(st['top3_overlap']/st['n'],2),spearman=round(float(np.nanmean(st['sp'])),3),
      differ_races=n,ai_win=round(st['ai_only_win']/n,3),fav_win=round(st['fav_win']/n,3),ai_t3=round(st['ai_only_t3']/n,3),fav_t3=round(st['fav_t3']/n,3),
      ai_tan_roi=round(st['ai_only_roi']/n,3),fav_tan_roi=round(st['fav_roi']/n,3))
print(json.dumps(out,ensure_ascii=False,indent=1))
# 人気薄を上位に評価: AI top3 の中の6番人気以下 / 逆に人気上位3頭でAI 6位以下
for yr in ('2024','2025','2026'):
    hi=dict(n=0,t3=0,tan=0.0,win=0); lo=dict(n=0,t3=0,win=0,tan=0.0)
    base=dict(n=0,t3=0)
    for g in groups:
        if year[g[0]]!=yr or np.isnan(P[g]).any() or len(g)<8 or (pop[g]==99).any(): continue
        rk=np.argsort(np.argsort(-P[g],kind='stable'))  # ai rank 0..
        for i,gi in enumerate(g):
            if pop[gi]>=6:
                base['n']+=1; base['t3']+=y[gi]
                if rk[i]<3: hi['n']+=1; hi['t3']+=y[gi]; hi['win']+=fin[gi]==1; hi['tan']+= (od[gi] if fin[gi]==1 else 0)
            if pop[gi]<=3 and rk[i]>=5:
                lo['n']+=1; lo['t3']+=y[gi]; lo['win']+=fin[gi]==1; lo['tan']+=(od[gi] if fin[gi]==1 else 0)
    print(yr,'6番人気以下 全体3着内率',round(base['t3']/base['n'],3),'| うちAI3位以内',hi['n'],round(hi['t3']/hi['n'],3),'単勝回収',round(hi['tan']/hi['n'],3),
          '|| 1-3番人気でAI6位以下',lo['n'],round(lo['t3']/lo['n'],3),'単勝回収',round(lo['tan']/lo['n'],3))
