from stats_io import *
from collections import Counter,defaultdict
def inventory(p):
    tally=Counter();rater=Counter();scope=Counter();cat=Counter();length=Counter()
    judges=defaultdict(set);sys=defaultdict(set)
    sc=defaultdict(set)
    print(p)
    with p.open() as fp:
        header=next(fp)
        for line in fp:
            fields=line.rstrip('\n').split('\t')
            length[len(fields)]+=1
            if len(fields)<9:continue
            m,doc,i,j,r,s,t,c,se=fields[:9]
            scope[(c,se)]+=1
            if not r.strip():continue
            tally[m]+=1;rater[r]+=1
            judges[m,doc,i].add(r);sys[m].add((doc,i))
            s=s.replace('<v>','').replace('</v>','')
            sc[doc,i].add(s)
    print('nfields',length, 'severity', Counter({se:sum(v for (c,y),v in scope.items() if se==y) for c,se in scope}))
    print('categories',scope.most_common(18))
    print('rater names',str(rater)[:300], 'num',Counter(map(len,judges.values())))
    print('n_sources',len(sc),'variants',Counter(map(len,sc.values())).most_common(10))
    print('n_systems',len(sys), [(m,len(x)) for m,x in sys.items()])
if __name__=='__main__':
    for p in sorted((ROOT/'external/wmt').rglob('*.tsv')):inventory(p)
