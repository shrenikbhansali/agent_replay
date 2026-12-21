"""Audit repeated neutral questions with two independent candidate responses."""
from cl_personas import *
from itertools import combinations
TOPICS=set('travel food entertainment music leisure sports outdoors fashion books reading cooking movies hobbies art shopping games pets gardening photography films television dining relaxation'.split())
def usable():
    assert sha(TWO)=='62abb042f529818a22be4ced84b683364f000af68608008c20186527740276d6'
    with TWO.open(encoding='utf-8-sig')as f:
        for j,r in enumerate(csv.DictReader(f)):
            item=prepared(r)
            if item is None:continue
            q,snip,choices=item
            yield dict(idx=j,user=r['persona_id'],question=q,normal=normal(q),snippet=snip,choice=choices[0],
                       topic=normal(r['topic_query']),preference=r['preference'],ptype=normal(r['pref_type']),
                       update=r['updated']=='True',category=normal(r['topic_preference']))
def by_question():
    groups=defaultdict(list)
    for r in usable():groups[r['normal']].append(r)
    return {k:v for k,v in groups.items()if len({u['user']for u in v})>=2}
def pairs():
    for k,group in by_question().items():
        matching=[]
        for a,b in combinations(group,2):
            if any(normal(a[x])==normal(b[x])for x in ('user','preference','choice')):continue
            matching.append((a,b))
        if matching:yield k,matching
def win(pair,key):
    sim=[[overlap(tokens(a[key]),tokens(b['choice']))for b in pair]for a in pair]
    unlinked=sum(fractional(v if i==0 else v[::-1])for i,v in enumerate(sim))/2
    correct=sim[0][0]+sim[1][1];wrong=sim[1][0]+sim[0][1]
    return unlinked,float(correct>wrong)+.5*(correct==wrong)
def daily(pair):return all(x['topic']in TOPICS for x in pair)
def same(pair):return pair[0]['ptype']==pair[1]['ptype']
def screen():
    out=[];counts=defaultdict(Counter);selected=defaultdict(list);show=Counter()
    for k,ps in pairs():
        row=dict(id=fp(k),n=len(ps),users=len({x['user']for p in ps for x in p}),
                 types=len({x['ptype']for p in ps for x in p}),words=len(k.split()))
        for t,test in [('different',lambda p:True),('same_type',same),('hobby',daily),('both',lambda p:daily(p)and same(p))]:
            cand=[pair for pair in ps if test(pair)]
            row[t]=len(cand)
            if not cand:continue
            seed=min(cand,key=lambda p:fp(['212',p[0]['idx'],p[1]['idx']]))
            selected[t].extend(seed)
            counts[t]['questions']+=1
            counts[t]['pairs']+=len(cand)
            counts[t]['both_updated']+=int(all(x['update']for x in seed))
            counts[t]['same_topic']+=int(seed[0]['topic']==seed[1]['topic'])
            for name in ('snippet','preference'):
                q,r=win(seed,name)
                counts[t][name]+=q;counts[t][name+'_match']+=r
            if t=='both'and len(k)<=110 and re.fullmatch("[a-z ?,.'-]+",k)and show[t]<8:
                print('example',seed[0]['topic'],seed[0]['ptype'],k,flush=True)
                show[t]+=1
        out.append(row)
    save(OUT/'pairs.csv',out)
    summaries=[]
    for key,z in counts.items():
        for term in ('user','preference','snippet','choice'):
            z['distinct_'+term]=len({normal(v[term])for v in selected[key]})
        for term in ('preference','preference_match','snippet','snippet_match'):z[term]/=z['questions']
        summaries.append(dict(subset=key,**z))
        print('screen',key,z)
    save(OUT/'pair_summary.csv',summaries)
if __name__=='__main__':screen()
