"""Summarize the complete small-sample reuse grid from study 102."""
import csv,math
from pathlib import Path
from itertools import combinations
import stats_io as io

BASE=io.RES/'confidence'
levels='1/16 1/6 1/4 3/8 9/20 abs'.split()
pairs=[' '.join(p)for p in combinations(levels,2)]
five,six=' '.join(levels[:-1]),' '.join(levels)
def read():
    allcases={}
    for n in range(4,9):
        for w in [1,2]:
            for b in sorted({1,2,3,4,n}):
                path=BASE/f'game_{n}_{w}_{b}.csv'
                cases=io.csv_rows(path)
                assert len(cases)==23
                tab={row['tasks']:row for row in cases}
                assert set(tab)==set([*levels,*pairs,five,six])
                allcases[n,w,b]=tab
                for t,r in tab.items():
                    assert tuple(int(r[k])for k in ('n','W','b'))==(n,w,b)
                    for k in ('lo','hi','seconds','gap'):r[k]=float(r[k])
                    assert r['gap']<=5e-5 and r['lo']>0 and abs(r['hi']-r['lo']-r['gap'])<1e-9
                    if t in levels:continue
                    assert r['kind']=='reuse'
                    r['l']=float(r['lo_ratio']);r['u']=float(r['hi_ratio'])
                    assert r['u']>=r['l']-1e-7 and r['l']>=1
                    assert r['u']-r['l']<5e-5
                for a,c in zip(levels[:4],levels[1:5]):
                    assert tab[a]['hi']+1e-7>=tab[c]['lo']
                # The price of sharing across all levels must dominate each pair.
                for p in pairs:
                    assert tab[p]['l']<=tab[six if 'abs'in p else five]['u']+1e-7
                if b!=1:
                    prev=min(4,b-1)
                    for level in levels:assert tab[level]['lo']<=allcases[n,w,prev][level]['hi']+1e-7
    return allcases

def main():
    tabs=read()
    flat=[x for key,v in tabs.items() for x in v.values()]
    assert len(flat)==1104
    io.write('confidence/grid.csv',flat)
    print(len(flat),'max numerical gap',max(abs(r['gap'])for r in flat),'max relative bracket',
          max(r.get('u',0)-r.get('l',0)for r in flat))
    summary=[]
    for (n,w,b),tab in tabs.items():
        def best(a):return max((tab[t]for t in a),key=lambda r:r['l'])
        pair=best([p for p in pairs if 'abs' not in p])
        ab=best([p for p in pairs if 'abs' in p])
        summary.append(dict(n=n,W=w,b=b,**{level:tab[level]['hi']for level in levels},pair=pair['tasks'],
                       low=pair['l'],high=pair['u'],vs_abs=ab['tasks'],ab_low=ab['l'],ab_high=ab['u'],
                       all_low=tab[five]['l'],all_high=tab[five]['u'],joint_low=tab[six]['l'],joint_high=tab[six]['u']))
    io.write('confidence/summary.csv',summary)
    for b in [1,2,3,4,'seq','all']:
        sel=[r for r in summary if b=='all'or r['b']==(r['n']if b=='seq'else b)]
        print('horizon',b,'hits',sum(r['low']>1.0001 for r in sel),'of',len(sel))
        for what in ['low','ab_low','all_low','joint_low']:
            row=max(sel,key=lambda r:r[what])
            print(what,row['n'],row['W'],row['b'],row[what],row.get({'low':'pair','ab_low':'vs_abs'}.get(what,'') ,''))
    print('5-1-3',[(t,tabs[5,1,3][t]['hi'])for t in ['1/4','3/8','1/4 3/8']])
if __name__=='__main__':main()
