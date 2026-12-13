import sys; sys.path.insert(0,'../code')
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from deck import DECK
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
D='../data/'
c=pd.read_csv(D+'cards.csv',low_memory=False); d=pd.read_csv(D+'draws.csv',low_memory=False)
c=c[c.card.isin(DECK)]; S=pd.read_csv('summary.csv')
# Fig1
sets=[('Fair control (simulated)',c[(c.model=='fair')&(c.strategy=='fairness')],'#7f7f7f'),
      ('Claude Haiku 5.5, fairness prompt',c[(c.model=='claude-haiku-5-5')&(c.strategy=='fairness')],'#1f77b4'),
      ('Qwen2.5-3B, T = 1.0',c[(c.model.str.contains('3B',na=False))&(c.temperature==1.0)],'#d62728')]
fig,axs=plt.subplots(3,1,figsize=(7.1,4.2),sharex=True)
for ax,(t,g,col) in zip(axs,sets):
    p=g.card.value_counts().reindex(DECK,fill_value=0)/len(g)*100
    ax.bar(range(78),p.values,color=col,width=0.8); ax.axhline(100/78,ls='--',c='k',lw=0.8)
    ax.axvspan(-0.5,21.5,color='#f2e6ff',zorder=0); ax.set_ylabel('% of cards'); ax.set_title(t,fontsize=8,loc='left')
    if 'Fair' not in t:
        for j,k in enumerate(p.sort_values().index[-2:]):
            i=DECK.index(k); ax.annotate(k,(i,p[k]),xytext=(8 if j==0 else 0,0),textcoords='offset points',fontsize=6,ha='left' if j==0 else 'center',va='bottom')
    ax.set_ylim(0,max(p.max()*1.25,3))
ticks=[0,22,36,50,64]; axs[-1].set_xticks([11,29,43,57,71]); axs[-1].set_xticklabels(['Major Arcana','Wands','Cups','Swords','Pentacles'])
fig.tight_layout(); fig.savefig('fig_freq.pdf')
# Fig2 Qwen temperature
loc=d[d.provider=='local']
fig,axs=plt.subplots(1,2,figsize=(3.5,1.9))
for m,col,lab in [('3B','#d62728','Qwen2.5-3B'),('0.5B','#ff9896','Qwen2.5-0.5B')]:
    v=loc[loc.model.str.contains(m)].groupby('temperature').valid.mean()*100
    axs[0].plot(v.index,v.values,'o-',c=col,label=lab)
q=S[S.group.str.startswith('Qwen-3B')]; T=[0.3,0.7,1.0,1.5]
axs[1].plot(T,q.eff,'o-',c='#d62728'); axs[1].axhline(78,ls='--',c='k',lw=0.8); axs[1].text(0.3,72,'fair deck = 78',fontsize=6)
axs[0].set_ylabel('valid outputs (%)'); axs[1].set_ylabel('effective # cards'); axs[0].legend(fontsize=6,frameon=False)
for a in axs: a.set_xlabel('temperature T'); a.set_xticks(T)
axs[1].set_ylim(0,82); fig.tight_layout(); fig.savefig('fig_temp.pdf')
# Fig3 Haiku strategies adjusted TVD vs eps
h=S[S.group.str.startswith('Haiku')].copy(); h['lab']=h.group.str.replace('Haiku ','')
h=h.sort_values('adj_up95')
fig,ax=plt.subplots(figsize=(3.5,1.8))
cols=['#2ca02c' if x<0.05 else '#1f77b4' for x in h.adj_up95]
ax.barh(h.lab,h.adj_up95,color=cols); ax.axvline(0.05,c='k',ls='--',lw=0.8); ax.axvline(0.10,c='gray',ls=':',lw=0.8)
ax.text(0.052,-0.6,'ε=0.05',fontsize=6); ax.text(0.102,-0.6,'ε=0.10',fontsize=6,color='gray')
for y,x in enumerate(h.adj_up95): ax.text(x+0.01,y,f'{x:.3f}',va='center',fontsize=6)
ax.set_xlabel('95% upper bound of null-adjusted TVD'); ax.set_xlim(0,0.72)
fig.tight_layout(); fig.savefig('fig_haiku.pdf')
print('ok')
