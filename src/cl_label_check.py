"""Test roles and token equality within control families independently."""
from cl_label import *
from transformers import AutoTokenizer
def check(tok,s):
    ref=third.synthetic(s,'steady')
    sim=imagined(s)
    assert len(sim)==len({r['request']for r in sim})==5120
    p=simulated(s)
    def enc(x):return tok(x,add_special_tokens=False,return_attention_mask=False).input_ids
    answers=enc([' '+t[1]for t in ref])
    hist={}
    for k in VARIANTS:
        rows=training(s,0,k);assert rows==training(s,1,k)and len(rows)==N*TOTAL
        q=[a[0]for a in rows];tg=[' '+a[1]for a in rows]
        codes=enc(q)
        assert enc([a+b for a,b in zip(q,tg)])==[a+b for a,b in zip(codes,answers)]
        bag=[Counter(w for r in codes[j:j+TOTAL]for w in r)for j in range(0,len(q),TOTAL)]
        pair=k[0]if k.endswith(('steady','shuffle'))else 'two'
        assert hist.setdefault(pair,bag)==bag
        cnt=np.zeros(2,dtype=int)
        for (x,y,u,d,t),(a,b,v,e,w)in zip(rows,ref):
            slots={z.split(': ')[0]:z.split(': ')[1] for z in x.splitlines()if z.startswith(('Traveler: ','Coordinator: '))}
            values=[slots.get(field)for field in ['Traveler','Coordinator']]
            assert (y,d,t)==(b,e,w) and v in NEW and all(z in NEW for z in slots.values())
            assert len(slots)==(2 if pair=='two'else 1)
            if pair=='two':assert list(slots)==['Coordinator','Traveler']
            else:assert list(slots)==[{'t':'Traveler','c':'Coordinator'}[pair]]
            if t!='flex':continue
            hit,=[line for line in x.splitlines()[-3:-1]if line.startswith(y+' | $')]
            goal=int('top rated'in hit)
            assert p[v,d]==goal
            cnt+=np.array([z is not None and p[z,d]==goal for z in values])
        if k in ('tsteady','tsecond'):assert cnt[0]==6144
        if k in ('csteady','cfirst'):assert cnt[1]==6144
        if k.endswith('shuffle'):assert 2800<cnt.sum()<3344
        print(s,k,cnt,flush=True)
        yield dict(seed=s,arm=k,rows=len(rows),corpus=sha(FEED),train=fp(rows),prompts=fp(q),
                   eval=test_fp(s),transfer=fp(sim),answers=fp(tg),traveler=cnt[0],coordinator=cnt[1])
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo7'),local_files_only=True,trust_remote_code=False)
    rows=[x for s in SEEDS for x in check(tok,s)]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('verified',sha(PROOF))
