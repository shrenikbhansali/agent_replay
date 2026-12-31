"""Prepare private judge inputs and hash-linked coverage with no comparison to grades."""
import os,json
from collections import Counter
from pathlib import Path
from rank2.rbench_stage import decode,sha,ROOT,save,norm,hid,DIGEST
EVID=ROOT/'rank2/evidence/rbench_stage.json'
PLAN=ROOT/'prereg/rank2_rbench_scoring.md'
BANK=ROOT/'rank2/evidence/rbench_bank.json'
BASE=ROOT/'.bench/rank2'
SUITES='livecodebench mmlupro bbh korbench finqa medqa kandk humaneval mbpp'.split()
def entries(s):
    a=json.loads(EVID.read_text());assert a['source']==DIGEST
    files={d['model']:f for f,d in a['files'].items() if d['suite']==s and
        d['split']==('test_1000' if s=='mmlupro' else 'test') and d['model']!='openrouter'}
    assert len(files)==dict(livecodebench=37,mmlupro=35,humaneval=22).get(s,20)
    return files

def cohort():
    common=sorted(set.intersection(*(set(entries(s)) for s in SUITES)))
    assert len(common)==20
    return common

def previous():
    x=set()
    for f in sorted((BASE/'bank').glob('*.jsonl')):
        for row in f.open():
            q,_=json.loads(row)
            x.add(hid(norm(q)))
    return x

def solution(d,s):
    if s=='livecodebench':
        v=d.get('prediction') or ''
        assert isinstance(v,str)
        return chr(96)*3+'python\n'+v+'\n'+chr(96)*3
    text=d.get('raw_output') or ''
    return text.rsplit('</think>',1)[-1].strip()

def system(s,path):
    assert path['suite']==s
    return path['model']

def load(s,models):
    a=json.loads(EVID.read_text());f=entries(s)
    data=[]
    for m in models:
        path=BASE/a['job']/f[m];v=a['files'][f[m]]
        assert m==system(s,v) and sha(path)==v['sha']
        arr=decode(path.read_bytes())['records']
        assert len(arr)==v['n'] and len(set(d['index'] for d in arr))==len(arr)
        data.append(arr)
    assert len(set(map(len,data)))==1
    return data

def process(s,prior,path,common):
    models=sorted(entries(s)) if s in ('livecodebench','mmlupro') else common
    x=load(s,models)
    missing=Counter();used=[];groups=[];fmt=[];ret=[];repeat=[]
    with path.open('x') as target:
        for index,u in enumerate(zip(*x)):
            assert len({d['index'] for d in u})==1
            if any(d.get('score') is None or not d.get('prompt') or not d.get('origin_query') for d in u):
                missing['null']+=1;continue
            prompts={d['prompt'] for d in u}
            originals={d['origin_query'] for d in u}
            if len(prompts)!=1 or len(originals)!=1:
                missing['prompt']+=1;continue
            prompt=prompts.pop()
            key=hid(norm(originals.pop()))
            if key in prior or hid(norm(prompt)) in prior:
                missing['overlap']+=1;continue
            answers=[solution(d,s) for d in u]
            flags=[bool(d.get('prediction')) if s=='livecodebench' else bool(v) for d,v in zip(u,answers)]
            fmt.append(flags)
            repeat.append(len(u)-len(set(answers)))
            used.append(index);groups.append(key)
            ret.append(sum('</think>' in d['raw_output'] for d in u))
            target.write(json.dumps([prompt,answers],ensure_ascii=False)+'\n')
    assert len(used)>50
    info=dict(suite=s,rows=len(used),records=len(x[0]),systems=models,common=common,
        slots=len(models)*len(used),groups=len(set(groups)),excluded=dict(missing),duplicate=sum(repeat),
        blank=sum(not a for b in fmt for a in b),stripped=sum(ret) if s!='livecodebench' else 0,
        identity=hid(json.dumps([used,groups,fmt])),sha=sha(path))
    idx=path.with_suffix('.ids')
    save(idx,dict(used=used,groups=groups,formatted=fmt))
    info['mapping']=sha(idx)
    return info
def check_manifest():
    z=json.loads(BANK.read_text())
    assert z['source']==sha(EVID) and z['plan']==sha(PLAN) and z['code']==sha(Path(__file__))
    assert list(z['suites'])==SUITES
    return z

def main():
    root=Path(os.environ['RANK_PRIVATE'])
    prior=previous();common=cohort()
    z=dict(job=os.environ['SLURM_JOB_ID'],plan=sha(PLAN),source=sha(EVID),code=sha(Path(__file__)),suites={})
    for s in SUITES:
        data=process(s,prior,root/(s+'.jsonl'),common)
        z['suites'][s]=data
        print(s,data['rows'],data['slots'],data['groups'],data['excluded'],data['blank'],data['duplicate'],
              data['stripped'],flush=True)
    save(root/BANK.name,z)
    print('PASS',len(z['suites']))
if __name__=='__main__':main()
