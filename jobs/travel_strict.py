"""Check gains on first-cohort prompts and the conditional population from study 185."""
import csv,collections
from pathlib import Path
import sys
for m in sys.argv[1:]:
 p=Path('results/cl/'+m)
 if not (p/'twins.csv').exists():continue
 def table(n):return list(csv.DictReader(open(p/(n+'.csv'))))
 obs={(r['seed'],r['i'],r['arm']):r for r in table('twins')}
 q=[(s,i)for s,i,k in obs if k=='warm'and int(obs[s,i,k]['both_correct'])and int(obs[s,i,'batch']['both_valid'])and int(obs[s,i,'batch']['same'])]
 out=[]
 for k in (r['arm']for r in table('full_mean')):
  for split in ('11','23','47','all'):
   subset=[obs[s,i,k]for s,i in q if s==split or split=='all']
   if not subset:continue
   out.append(dict(model=m,arm=k,split=split,n=len(subset),**{t:sum(float(row[t])for row in subset)/len(subset) for t in ('score','both_correct','both_wrong','same','both_valid')}))
  def value(n,c,**kw):
   r,=[r for r in table(n) if r['arm']==k and all(r[f]==v for f,v in kw.items())];return float(r[c])
  print(m,k,len(q),' '.join('%.2f'%(x*100)for x in [value('full_mean','correct'),value('choices_mean','both',team='old',view='flex'),value('response_mean','both_correct'),out[-1]['score'],value('choices_mean','success',team='old',view='raw'),value('choices_mean','success',team='new',view='flex'),value('identification_mean','correct',method='name'),value('full_mean','valid')]))
 for r in table('full_effects'):
  if r['arm'] in ('traveler','coordinator','count')and r['base']!=r['arm']:print(r['arm'],r['base'],[round(100*float(r[t]),2)for t in ('correct','correct_min','correct_max')])
 with (p/'strict.csv').open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
