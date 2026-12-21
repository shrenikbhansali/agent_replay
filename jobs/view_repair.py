from pathlib import Path
import csv,sys
for n in sys.argv[1:]or ['olmo1']:
 p=Path('results/cl/reopen_'+n)
 def table(k):
  return list(csv.DictReader(open(p/(k+'.csv'))))
 if not (p/'pooled.csv').exists():continue
 print(n,'B all, full, single, blank, unrelated, review, 3score, strict counts, direct, 3score, A all, A full')
 rows=table('pooled');t={(r['arm'],r['step'],r['cohort'],r['subset']):r for r in rows}
 for r in rows:
  k,j=r['arm'],r['step']
  if r['cohort']=='B' and r['subset']=='all' and (j=='256'or k=='nondefault'):
   u=t[k,j,'B','strict'];a=t[k,j,'A','all']
   def f(row,cols):return ' '.join('%.2f'%(100*float(row[c]))for c in cols.split())
   print(k,j,f(r,'direct_F direct_full direct_action ordinary unrelated review inv3_F'),u['requests'],f(u,'direct_F inv3_F'),f(a,'direct_F direct_full'))
 print('B 256 all and strict by split')
 for r in table('split'):
  if (r['cohort'],r['step'],r['subset'])==('B','256','all'):
   u=next(q for q in table('split')if all(q[t]==r[t]for t in ('arm','step','cohort','seed'))and q['subset']=='strict')
   print(r['arm'],r['seed'],f(r,'direct_F inv3_F'),u['n'],f(u,'direct_F'))
