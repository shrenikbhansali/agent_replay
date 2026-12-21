"""For each pair of steps prove equality of answer and input-token marginals. For timings verify full row counts."""
from cl_pairtime import *
from transformers import AutoTokenizer
import json
def audit(s,tok):
    names={subject_q(x):x for x in records().values()}
    displays=set();modes={'current','archive'}
    for batch in episodes(s):
        for t,y in batch:
            q,mode,menu,w=parse(t)
            if menu:displays.add(menu)
    cur={subject_q(x):x['values'][1]for x in records().values()}
    assert len(cur)==256
    assert {x['i']for x in horizon(s)}==set(records())
    blocks=alternatives(s)
    assert len(blocks)==1024
    inputs=list(dict.fromkeys(t+' '+y for b in blocks for pair in b for t,y in pair))
    codes={}
    for j in range(0,len(inputs),512):
        x=inputs[j:j+512]
        codes.update(zip(x,tok(x,add_special_tokens=False,return_attention_mask=False).input_ids,strict=True))
    widths=[];tokens=[];operation=[]
    for j,block in enumerate(blocks):
        qset=defaultdict(Counter);match=0
        assert len(block)==B
        for (t0,y0),(t1,y1) in block:
            q,a,b,w=parse(t0);r,c,d,v=parse(t1)
            x=names[q];key=x['key']
            assert (q,a,w,y0)==(r,c,v,y1)
            assert t0==prompt(q,a,b,w)and t1==prompt(q,c,d,v)
            assert y0==x['values'][int(a=='current')]
            qset[q][a]+=1
            for code in (b,d):
                assert not code or code in displays
                if code:
                    assert all(h==x['category']for h,_,_ in code)
                    assert len(code)==4
                    if a=='current':
                        assert dict((u,l)for _,u,l in code).get(key,cur[q])==y0
            assert key not in {u for _,u,_ in b}
            if t0!=t1:
                assert a=='current'and {u:l for _,u,l in d}[key]==y1
                match+=1
        assert match==4 and len(qset)==4 and all(n==dict(current=3,archive=2)for n in qset.values())
        def vocab(i,role):
            return Counter(tid for pair in block for q,y in [pair[i]]if parse(q)[1]==role for tid in codes[q+' '+y])
        assert all(vocab(0,r)==vocab(1,r)for r in modes)
        displays0=Counter(parse(x[0][0])[2]for x in block)
        displays1=Counter(parse(x[1][0])[2]for x in block)
        assert displays0==displays1
        lens=[[len(codes[x+' '+y])for pair in block for x,y in [pair[i]]]for i in (0,1)]
        assert sum(lens[0])==sum(lens[1])
        widths.append(((max(map(max,lens))+7)//8)*8)
        tokens.append(sum(lens[0]))
        operation.append([t[0][1]for t in block])
    z={};allpairs={};trace={}
    gates,order=make(s)
    for k in KIND:
        stream=history(s,k)
        assert len(stream)==N*B
        hits=exposure(s,k)
        assert len(hits)==256
        assert set(map(len,hits.values()))==({2}if k in MATCHED else {0}if k=='never'else {16})
        assert sorted(sum((list(o) for o in operation),[]))==sorted(y for x,y in stream)
        assert [y for q,y in stream]==[y for b in operation for y in b]
        if k in MATCHED:
            if not allpairs:allpairs=Counter(stream)
            assert allpairs==Counter(stream)
        trace[k]=[int(keep(k,event))for event in order]
        if k in ('quota','spread'):
            assert all(sum(trace[k][t:t+SPAN])==16 for t in range(0,N,SPAN))
        if k=='spread':assert np.flatnonzero(trace[k]).tolist()==list(range(3,N,8))
        z[k]=dict(sha=fp(stream),assignment=fp(trace[k]),hits=sum(trace[k]),exposure=fp(hits))
    assert len({v['sha']for v in z.values()})==len(KIND)
    h=dict(seed=s,specs=z,ordered_targets=fp(operation),widths=widths,tokens=tokens,completed=len(inputs),
        multiset=fp(sorted(allpairs.items())),test=fp(tests(s)),horizon=fp(horizon(s)))
    file=checkfile(s);file.parent.mkdir(exist_ok=True,parents=True)
    if file.exists():assert json.loads(file.read_text())==h
    else:file.write_text(json.dumps(h,indent=2))
    print('checked',s,len(blocks),len(trace),sum(tokens),B*sum(widths),len(allpairs),fp(h),flush=True)
if __name__=='__main__':
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo1'),local_files_only=True,trust_remote_code=False)
    for s in SEEDS:audit(s,tok)

