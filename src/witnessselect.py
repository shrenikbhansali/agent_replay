"""360. Hold learning schedule and all observed answers fixed, choose one trace per class."""
from witnessloss import bank,flatten,load,files
from witness import ROOT,WH,make,sha,read,write,loc,hashed,corpus
from school import sources
from schoollm import tokenize
import numpy as np,sys,collections
def modes(m):
    other=str(8-int(m))
    return ['rand','short','long','easy'+m,'hard'+m,'full'+m,'easy'+other]
def code(name):return 'W360'+name
def records(rows,seq):
    assert len(seq)==len(rows)
    return [[u,p,s[int(i)]]for i,(u,p,s)in zip(seq,rows)]
def design(rows,data):
    n=0;out=collections.defaultdict(list)
    for u,t,x in rows:
        # Modulo bias at most 4/2**256. Priors do not depend on order of other requests.
        out['rand'].append(int(hashed('360|'+u),16)%len(x))
        for m in '17':
            a=data[m][n:n+len(x)]
            def arg(attr,sign=1):return min(range(len(a)),key=lambda i:sign*a[i][attr])
            out['easy'+m].append(arg('mean'));out['hard'+m].append(arg('mean',-1));out['full'+m].append(arg('total'))
            if m=='1':
                out['short'].append(arg('length'));out['long'].append(arg('length',-1))
        n+=len(x)
    return dict(out)
def inputs(verify=False):
    rows=bank()
    if verify:assert rows==make()
    data={m:load(m)for m in '17'}
    if verify:
        from transformers import AutoTokenizer
        for m in '17':
            tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/('olmo'+m)),local_files_only=True,trust_remote_code=False)
            z=tokenize(tok,flatten(rows))
            assert len(z)==len(data[m])
            assert all((len(q),len(a))==(t['inp'],t['length'])for (u,q,a),t in zip(z,data[m]))
    assert all((a['inp'],a['length'])==(b['inp'],b['length'])for a,b in zip(data['1'],data['7']))
    assert records(rows,[0]*len(rows))==corpus(7,4,'Ball')
    return rows,data
def sell(name,examples):
    p=loc(7,4,code(name))
    data=dict(files={q.name:sha(q)for q in sources()},examples=examples)
    if p.exists():assert read(p)==data
    else:write(p,data)
    return sha(p)
def export():
    rows,data=inputs(True)
    q=design(rows,data);jobs={}
    begin=np.cumsum([0]+[len(t[2])for t in rows])[:-1]
    avg={}
    for key,seq in [('Ball',[0]*len(rows))]+list(q.items()):
        jobs[key]=sha(loc(7,4,'Ball'))if key=='Ball'else sell(key,records(rows,seq))
        a={m:[data[m][j]for j in begin+seq]for m in '17'}
        label=dict(moves=sum(i!=0 for i in seq),length=sum(r['length']for r in a['1']),
           loss=[float(np.mean([v['mean']for v in a[m]]))for m in '17'])
        avg[key]=label
        print('choice',key,label,flush=True)
    diff={k:{j:int(np.sum(np.asarray(seq)!=n))for j,n in q.items()}for k,seq in q.items()}
    print('disagree',diff['easy1']['easy7'],flush=True)
    dst=WH/'choices.json'
    assert not dst.exists()
    print('ready',write(dst,dict(code=sha(ROOT/'src'/'witnessselect.py'),jobs=jobs,assignment=q,means=avg,differences=diff)))
def check():
    rows,data=inputs()
    decisions=read(WH/'choices.json')
    assert decisions['code']==sha(ROOT/'src'/'witnessselect.py')
    assert decisions['assignment']==design(rows,data)
    for k,seq in decisions['assignment'].items():
        assert sha(loc(7,4,code(k)))==decisions['jobs'][k]
        assert corpus(7,4,code(k))==records(rows,seq)
    return decisions
if __name__=='__main__':export()
