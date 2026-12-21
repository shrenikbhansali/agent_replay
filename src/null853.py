"""Planted checks of group weights, deployment minima, pairings and crossed retrieval."""
import sqlite3
from score853 import analyze,exposures,MODES,REPS,SERVE,METRICS,np
for m in ('olmo7','olmo1'):
    z,s=exposures(m);assert len(z)==1665 and len(s)==30
    for x in s:print(m,x['block'],x['policy'],x['level'],round(x['absolute_share'],4),x['max_excess'])
rows=[]
for j in range(50):
    for i in range(1+(j==0)):
        for b in REPS:
            for p in MODES:
                for h in SERVE:
                    # T drops a different view in each fit. R succeeds only on API 0.
                    obs=int((p=='T'and h[0]!='DFR'[int(b)-1])or(p=='R'and j==0)or(p=='P'and h[-1]=='E'))
                    rows.append(dict(api=str(j),key=str(j)+'.'+str(i),novel=1,release=1+int(j>11)+int(j>24)+int(j>36),
                                 policy=p,block=b,view=h,**dict.fromkeys(METRICS,obs)))
d=analyze('sim',rows,draws=51)
s={(x['part'],x['retrieval'],x['policy'],x['view']):x for x in d['means']+d['effects']if x['subset']=='all'and x['block']=='mean'and x['metric']=='joint'}
for r in 'WE':
    for g,f in [('earlier',1/37),('last',0),('all',1/50)]:
        def get(p,h):return s[g,r,p,h]['value']
        assert abs(get('T','mean')-.75)<1e-11 and get('T','min')==0
        assert abs(get('R','mean')-f)<1e-11 and abs(get('R','min')-f)<1e-11
        assert abs(get('P','mean')-.5*(r=='E'))<1e-11
        assert abs(get('T-R','mean')-.75+f)<1e-11 and abs(get('T-R','min')+f)<1e-11
        assert s[g,r,'T','min']['hi']==0
print('all checks passed')
