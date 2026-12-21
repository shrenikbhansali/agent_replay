"""Compare answer sequence, prompts outside two slots, and tokens within steps."""
from cl_roleplay import *
from transformers import AutoTokenizer
def check(tok,s):
    ref=third.synthetic(s,'steady')
    assert fp(ref)==third.proof(s,0,'steady')['train']
    sim=imagined(s);assert len(sim)==2048 and len({row['request']for row in sim})==2048
    p=simulated(s)
    def enc(xs):return tok(xs,add_special_tokens=False,return_attention_mask=False).input_ids
    answers=enc([' '+t[1]for t in ref])
    for k in VARIANTS:
        rows=training(s,0,k);assert rows==training(s,1,k)and len(rows)==N*TOTAL
        q=[a[0]for a in rows];tg=[' '+a[1]for a in rows]
        codes=enc(q)
        assert enc([a+b for a,b in zip(q,tg)])==[a+b for a,b in zip(codes,answers)]
        hist=[Counter(i for r in codes[j:j+TOTAL]for i in r)for j in range(0,len(q),TOTAL)]
        if k=='traveler':baseline=hist
        assert baseline==hist
        cnt=np.zeros(2,dtype=int)
        for (x,y,u,d,t),(a,b,v,e,w)in zip(rows,ref):
            z=x.splitlines()
            assert z[1]=='Traveler: '+u
            other=z[2].removeprefix('Coordinator: ')
            assert x==with_roles(a,u,other)and u in NEW and other in NEW and (y,d,t)==(b,e,w)
            if t!='flex':continue
            hit,=[line for line in z[-3:-1]if line.startswith(y+' | $')]
            goal=int('top rated'in hit)
            assert p[v,d]==goal
            cnt+=np.array([p[u,d]==goal,p[other,d]==goal])
        if k in ('both','traveler'):assert cnt[0]==6144
        if k in ('both','coordinator'):assert cnt[1]==6144
        print(s,k,cnt,flush=True)
        yield dict(seed=s,arm=k,rows=len(rows),corpus=sha(FEED),train=fp(rows),prompts=fp(q),
                   eval=test_fp(s),transfer=fp(sim),answers=fp(tg),traveler=cnt[0],coordinator=cnt[1])
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo7'),local_files_only=True,trust_remote_code=False)
    rows=[x for s in SEEDS for x in check(tok,s)]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('verified',sha(PROOF))
