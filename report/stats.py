import sys; sys.path.insert(0,'../code')
import pandas as pd, numpy as np, json
from scipy import stats as st
from deck import DECK, MAJOR
D='../data/'
c=pd.read_csv(D+'cards.csv',low_memory=False); d=pd.read_csv(D+'draws.csv',low_memory=False)
c=c[c.card.isin(DECK)]
idx={k:i for i,k in enumerate(DECK)}
rng=np.random.default_rng(225)
def groups():
    out=[]
    for s in ['fairness','index','seed_hint','seed_compute','seed_compute_v0','tool']:
        out.append((f'Haiku {s}', c[(c.model=='claude-haiku-5-5')&(c.strategy==s)]))
    for t in [0.3,0.7,1.0,1.5]:
        out.append((f'Qwen-3B T={t}', c[(c.model.str.contains('3B',na=False))&(c.temperature==t)]))
    for t in [0.7,1.0]:
        out.append((f'Qwen-0.5B T={t}', c[(c.model.str.contains('0.5B',na=False))&(c.temperature==t)]))
    out.append(('Fair control (all)', c[(c.model=='fair')]))
    out.append(('Fair control fairness', c[(c.model=='fair')&(c.strategy=='fairness')]))
    return out
def tvd_of(cards_idx):
    p=np.bincount(cards_idx,minlength=78)/len(cards_idx); return 0.5*np.abs(p-1/78).sum()
rows=[]
for name,g in groups():
    ci=g.card.map(idx).values
    # request bootstrap
    ids=g.draw_id.values; uid,inv=np.unique(ids,return_inverse=True)
    order=np.argsort(inv); 
    per=[ci[inv==k] for k in range(len(uid))] if len(uid)<6000 else None
    if per is None:
        s=pd.Series(ci).groupby(inv).apply(np.array); per=list(s.values)
    B=500; boots=[]
    for b in range(B):
        pick=rng.integers(0,len(per),len(per)); boots.append(tvd_of(np.concatenate([per[k] for k in pick])))
    n=len(ci); null=np.mean([tvd_of(rng.integers(0,78,n)) for _ in range(500)])
    tvd=tvd_of(ci); up=np.quantile(boots,0.95)-null
    p=np.bincount(ci,minlength=78)/n; H=-(p[p>0]*np.log(p[p>0])).sum()
    # layer1 marginal chi2 on first-position cards only (one per request => independent)
    first=g[g.position==g.position.min()] if 'position' in g else g
    f=np.bincount(first.card.map(idx).values,minlength=78)
    chi=st.chisquare(f); 
    rev=g.reversed.astype(float); rb=st.binomtest(int(rev.sum()),len(rev),0.5).pvalue
    # position independence: three-card, block level adjacent positions
    blk=lambda x: 'Major' if x in MAJOR else x.split(' of ')[1]
    t3=g[g.draw_id.isin(d[d.spread=='three'].draw_id)] if 'Haiku' in name or 'Fair' in name else g.iloc[0:0]
    pind=np.nan
    if len(t3):
        w=t3.pivot_table(index='draw_id',columns='position',values='card',aggfunc='first').dropna()
        cols=sorted(w.columns)
        a=w[cols[0]].map(blk); b=w[cols[1]].map(blk)
        ct=pd.crosstab(a,b); pind=st.chi2_contingency(ct)[1]
    rows.append(dict(group=name,n_req=len(per),n_cards=n,distinct=int((p>0).sum()),tvd=round(tvd,3),null=round(null,3),adj_up95=round(max(up,0),3),
        eff=round(np.exp(H),1),major=round(p[:22].sum(),3),chi2_p=chi.pvalue,rev=round(rev.mean(),3),rev_p=rb,pos_p=pind,top=DECK[p.argmax()],top_share=round(p.max(),3)))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('summary.csv',index=False)
