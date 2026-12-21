"""Check prompt pairs, visibility of client preferences and per-step unigram equality."""
from cl_return import *
from transformers import AutoTokenizer
def check(tok,s):
    Z=NEW
    phase=N//4
    def tokens(xs):
        return tok(xs,add_special_tokens=False,return_attention_mask=False).input_ids
    base=training(s,0,'steady')
    assert not set(fresh(s))&set().union(*split(s).values())
    assert len(fresh(s))==52 and set(NEW).isdisjoint(USERS)
    spec={}
    for u in Z:
        xt='Traveler: '+u+'\n'
        assert xt not in spec
        spec[xt]=u
    def merge(xs):return Counter(v for x in xs for v in x)
    def regroup(ids):
        return [merge(ids[i:i+TOTAL]) for i in range(0,len(ids),TOTAL)]
    codes=tokens([a for a,*_ in base])
    base_hist=regroup(codes)
    test=test_fp(s)
    for k in VARIANTS:
        data=training(s,0,k)
        assert len(data)==N*TOTAL and data==training(s,1,k)
        consistent={(client,d):Counter()for client,d in product(Z,DOMAIN)}
        for (x,y,u,d,t),(a,b,v,e,w)in zip(data,base):
            assert x.splitlines()[1]=='Traveler: '+u
            assert x.replace('\nTraveler: '+u+'\n','\nTraveler: '+v+'\n')==a
            assert (y,d,t)==(b,e,w) and u in Z
            if t=='flex':
                row,=[name for name in x.splitlines()[3:5] if name.startswith(y+' | $')]
                goal=int('top rated'in row)
                assert goal==simulated(s)[v,d]
                consistent[u,d][goal]+=1
        n=sum(sum(v.values())for v in consistent.values())
        assert n==6144 and all(sum(z.values())>0 for z in consistent.values())
        acc=sum(max(v.values())for v in consistent.values())/n
        if k in ('rename','steady'):assert acc==1.
        plain=[row[0] for row in data]
        encoded=tokens(plain)
        names=[' '+row[1] for row in data]
        tails=tokens(names)
        full=tokens([x+y for x,y in zip(plain,names)])
        assert all(a+b==c for a,b,c in zip(encoded,tails,full))
        hist=regroup(encoded)
        same=sum(a==b for a,b in zip(hist,base_hist))
        if k in ('reshuffle','steady'):assert same==N
        if k in ('rename','pass'):
            for j in range(4):
                slots=slice(j*phase*TOTAL,(j+1)*phase*TOTAL)
                assert merge(encoded[slots])==merge(codes[slots])
        summary=dict(seed=s,arm=k,rows=len(data),corpus=sha(FEED),train=fp(data),prompts=fp(plain),
            eval=test,identifiable=acc,matched=same,delta_tokens=sum(map(len,encoded))-sum(map(len,codes)),
            total_divergence=sum((merge(encoded)-merge(codes)).values()),answers=fp(names))
        print(s,k,acc,same,summary['delta_tokens'],summary['total_divergence'],flush=True)
        yield summary
if __name__=='__main__':
    assert sha(ROOT/'models/olmo1/tokenizer.json')==sha(ROOT/'models/olmo7/tokenizer.json')
    t=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo1'),local_files_only=True,trust_remote_code=False)
    summaries=[r for s in SEEDS for r in check(t,s)]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]))
        w.writeheader();w.writerows(summaries)
    print('verified',sha(PROOF))
