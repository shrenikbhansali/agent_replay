"""Evaluation and verified log creation. Only the agent's own accepted call is retained as supervision."""
import json,sys
from collections import Counter,defaultdict
from api_data import ROOT,OUT,read,write,hashid,sha,fn,parse,accepted,dump
def completed(pattern,end='done.json'):
    found=sorted(d for d in (ROOT/'runs').glob(pattern+'_*')if(d/end).exists())
    assert len(found)==1,(pattern,found)
    return found[0]
def verify(d,names):
    h=read(d/'hashes.json')
    for k in names:
        assert h[k]==sha(d/'code'/k)==sha(ROOT/'src'/k), (k,d)
    return h
def load_calls(d):
    stats=read(d/'done.json')
    f=d/'calls.jsonl'
    assert stats['file']==sha(f)
    rows=[json.loads(row)for row in f.open()]
    assert stats['prompts']==len(rows)
    assert stats['output']==sum(len(r['ids'])for r in rows)
    assert stats['input']==sum(r['inp']for r in rows)
    return stats,rows
def bankfile(m):return OUT/f'proofs265_{m}.json'
def evaluate(m,n):
    tasks=read(fn('train','tasks'));y=read(fn('train','y'))
    assert set(tasks)==set(y)
    codes=('api_prompts.py','api_collect.py','solver_collect.py','api_data.py','lmcore.py')
    allrows={};files={};st=Counter()
    for i in range(n):
        d=completed(f'api265_{m}_{i}of{n}')
        verify(d,codes)
        a=read(d/'args.json')
        assert a['part']==i and a['total']==n and a['model']==m and a['limit']==128
        s,rows=load_calls(d)
        assert s['tasks']==sha(fn('train','tasks'))and s['pages']==sha(fn('train','pages'))
        files[d.name]=s['file']
        assert {r['uid']for r in rows}==set(list(tasks)[i::n])
        for r in rows:
            key=r['policy'],r['uid']
            assert key not in allrows
            allrows[key]=r
        st.update({k:s[k]for k in ('prompts','input','output','truncated','seconds')})
    assert len(allrows)==2*len(tasks)
    bank={};report=[];codes=Counter()
    for u,x in tasks.items():
        status=''
        for arm in ('page','bare'):
            r=allrows[arm,u]
            ok=accepted(r['response'],y[u])
            try:arg=parse(r['response']);valid=True
            except (ValueError,OverflowError,RecursionError):arg=None;valid=False
            if ok:bank.setdefault(u,{})[arm]=arg
            status+=str(int(ok))
            report.append(dict(uid=u,arm=arm,name=x['name'],accepted=ok,obj=valid,generated=len(r['ids']),inp=r['inp'],eos=r['eos']))
        codes[status]+=1
    print(m,st,'page/bare',codes,'tools',len({tasks[u]['name']for u in bank if'page'in bank[u]}))
    write(bankfile(m),bank)
    write(OUT/f'eval265_{m}.json',dict(rows=report,files=files,codes=codes,stats=st))
if __name__=='__main__':evaluate(sys.argv[1],int(sys.argv[2]))
