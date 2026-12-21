"""Audit labels, subject binding and actual token inventories on both modes."""
from cl_roles import *
from cl_delta_report import DEST,save
from transformers import AutoTokenizer
def exercise(s,tok):
    mm=stream(s,'literal');dd=stream(s,'remove')
    assert edited(s,'MM')==mm and edited(s,'DD')==dd
    order=schedule(s)[0]
    assert sorted(order)==list(range(N))
    by_name={subject_q(x):x for x in records().values()}
    refs={x['key']:x['values'][1] for x in records().values()}
    assert len(by_name)==len(refs)==256
    token={}
    inventory={}
    role={'current':0,'archive':1}
    for k in (*CROSS,*TIME):
        rows=edited(s,k)
        opts=design(s,k)
        assert len(rows)==B*N==len(mm)
        if k in TIME:assert Counter(opts)=={'MM':N//8,'UU':N-N//8}
        counts=Counter()
        for j,((text,y),(prior,target))in enumerate(zip(rows,mm,strict=True)):
            q,m,h,w=parse(text);qq,mmode,a,ww=parse(prior)
            assert(q,m,w,y)==(qq,mmode,ww,target)
            assert text==prompt(q,m,h,w)
            x=by_name[q];key=x['key']
            o,c,e=x['values']
            assert y==(o if m=='archive'else c)
            if not any(u==key for g,u,v in a):
                assert text==prior
                continue
            f=opts[j//B][role[m]]
            counts[m,f]+=1
            if f=='M':assert text==prior
            if f=='D':assert not h
            if f in ('U','V'):
                assert len(h)==4 and all(g==x['category']for g,u,v in h)
                assert {u for g,u,v in h}.isdisjoint(u for g,u,v in a)
                if f=='V':
                    assert [v for g,u,v in h]==[v for g,u,v in a]
                else:
                    assert all(refs[u]==v for g,u,v in h)
                    assert {v for g,u,v in h}.isdisjoint(v for g,u,v in a)
            value=dict((u,v)for g,u,v in h).get(key,c)
            assert y==(o if m=='archive'else value)
        miss=list(dict.fromkeys(x for x,y in rows if x not in token))
        for start in range(0,len(miss),512):
            batch=miss[start:start+512]
            z=tok(batch,add_special_tokens=False,return_attention_mask=False).input_ids
            token.update(zip(batch,z,strict=True))
        out=dict(seed=s,method=k,sha=fp(rows))
        for m,i in role.items():
            assert sum(counts[m,f]for f in 'MDUV')==4*N
            vocab=Counter(t for x,y in rows if parse(x)[1]==m for t in token[x])
            if k in CROSS:
                assert inventory.setdefault((m,k[i]=='D'),vocab)==vocab,(s,k,m)
            out[m]=sum(vocab.values());out[m+'_matched']=counts[m,'M']
        print(s,k,*list(out.values())[3:],flush=True)
        yield out
if __name__=='__main__':
    t=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo7'),local_files_only=True,trust_remote_code=False)
    rows=[]
    for s in SEEDS:
        rows.extend(exercise(s,t))
        save(DEST/'roles7_check.csv',rows)
    print('verified',len(rows))
