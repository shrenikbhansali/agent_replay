"""Freeze prompt-level splits, API flags and identity checks without computing any metrics."""
import json,os
from pathlib import Path
from collections import Counter
from rank2.rbench_bank import check_manifest,BANK,BASE,ROOT,SUITES,hid,sha,load,norm,save
SALT='acl-ranking-llmrouterbench-0'
MANIFEST=ROOT/'rank2/evidence/rbench_enroll.json'
def part(key):
    return 'select' if hid(SALT+key)[0]<'8' else 'assess'
def ids(bank,s):
    rec=bank['suites'][s]
    path=BASE/bank['job']/(s+'.ids')
    assert sha(path)==rec['mapping']
    v=json.loads(path.read_text())
    k,g,f=v['used'],v['groups'],v['formatted']
    assert hid(json.dumps([k,g,f]))==rec['identity']
    assert len(g)==len(f)==len(k)==rec['rows']
    assert len(set(g))==rec['groups']
    return k,g,f

def flags(u):
    return ([d['raw_output'].lstrip().startswith('Generation failed:') for d in u],
            [str(d['completion_tokens']) in ('0','0.0') for d in u])

def inspect(bank,s):
    rec=bank['suites'][s];m=rec['systems']
    idx,g,fmt=ids(bank,s)
    rows=load(s,m)
    size=len(m)
    error=[];null=[];truth=[];pred=[];score=[]
    for i,k in enumerate(idx):
        u=[d[k] for d in rows]
        assert len(u)==size and all(hid(norm(d['origin_query']))==g[i] for d in u)
        assert len({d['prompt'] for d in u})==1
        a,b=flags(u)
        error.append(a);null.append(b)
        truth.append(len({hid(json.dumps(d['ground_truth'],sort_keys=True)) for d in u})==1)
        pred.append([bool(str(d['prediction'] or '').strip()) for d in u])
        score.append([d.get('score') is not None for d in u])
    assert all(map(all,score))
    sides={}
    for name in ['select','assess']:
        ix=[i for i,h in enumerate(g) if part(h)==name]
        def cells(x):
            return dict(count=sum(sum(x[i]) for i in ix),rows=sum(any(x[i]) for i in ix),
                        complete=sum(all(x[i]) for i in ix))
        sides[name]=dict(n=len(ix),groups=len({g[i] for i in ix}),
            id=hid(repr([(idx[i],g[i]) for i in ix])),
            api_failures=cells(error),zero_completion=cells(null),nonempty_answer=cells(fmt),
            nonempty_prediction=cells(pred),different_truth=sum(not truth[i] for i in ix),
            flags=hid(repr([(error[i],null[i],pred[i],truth[i]) for i in ix])))
    assert sum(x['groups'] for x in sides.values())==len(set(g))
    return sides,set(g)

def header():
    return dict(code=sha(Path(__file__)),bank=sha(BANK),salt=SALT)
def check():
    bank=check_manifest()
    z=json.loads(MANIFEST.read_text())
    assert z['meta']==header()
    return bank,z
def main():
    bank=check_manifest()
    z=dict(job=os.environ['SLURM_JOB_ID'],meta=header(),panels={},cross={})
    seen={}
    for s in SUITES:
        u,q=inspect(bank,s)
        z['panels'][s]=u
        z['cross'][s]={p:len(t&q) for p,t in seen.items()}
        seen[s]=q
        print(s,[(v['n'],v['groups'],v['api_failures']['count'],v['zero_completion']['count'],
            v['nonempty_answer']['complete'],v['different_truth']) for v in u.values()],flush=True)
    z['groups']=len(set.union(*seen.values()))
    save(Path(os.environ['RANK_PRIVATE'])/MANIFEST.name,z)
    print('PASS',z['groups'],sum(sum(u.values()) for u in z['cross'].values()))
if __name__=='__main__':main()
