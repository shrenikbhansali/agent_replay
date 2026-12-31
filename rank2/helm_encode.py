"""Deduplicate across all HELM treatments before the grade-free scoring pass."""
import json,os,sys
from pathlib import Path
import numpy as np
from rank2 import direct_encode as lm,rbench_encode as rm
from rank2.acquire import ROOT,sha
from rank2.encode import BASE,sig,CAP
from rank2.weights import verify

DIR=ROOT/'rank2/evidence'
SUITES=['cq','ce','cw','oq','oe']
REWARDS=['l1','q17','q4','tulu']
DIRECT=sorted(lm.MODELS)
TAGS=REWARDS+DIRECT
GOAL=('Is the candidate short answer factually correct for the question? Use the passage as evidence '
      'when helpful. Accept a correct short answer without explanation. Treat a missing answer as incorrect.')
HOME=BASE/'helm/tokens'
SEED=2026123181

def pins(tag):
    paths=[ROOT/'prereg'/s for s in ['rank2_helm_design.md','rank2_helm_scoring.md']]
    assert GOAL in paths[1].read_text()
    paths.extend([DIR/'helm_stage.json',DIR/'helm_enroll.json',Path(__file__).resolve(),
                 ROOT/'rank2/helm_enroll.py',ROOT/'rank2/helm_stage.py',ROOT/'rank2/encode.py'])
    if tag in DIRECT:
        paths.extend([ROOT/'rank2/direct_encode.py',lm.manifest(tag),ROOT/'prereg/rank2_direct.md'])
    else:
        paths.extend([DIR/f'{tag}_lock.json',ROOT/'src/v4/style_data.py',
                      ROOT/'rank2/rbench_encode.py',ROOT/'rank2/weights.py'])
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def target(tag):return DIR/f'helm_enc_{tag}.json'
def read(tag):
    z=json.loads(target(tag).read_text())
    assert z['pins']==pins(tag) and z['tag']==tag and z['order']==SUITES
    p=HOME/tag/'all.npz'
    assert z['file']==sha(p)
    with np.load(p,allow_pickle=False) as f:x=dict(f)
    assert z['token']['sig']=={k:sig(v) for k,v in x.items()}
    assert np.array_equal(np.diff(x['offset'])[x['ref']],np.minimum(x['raw'],CAP))
    return x,z

def rows(x,n):
    return {task:slice(j*n,(j+1)*n) for j,task in enumerate(SUITES)}

def main(tag):
    from rank2.helm_enroll import enrollment
    os.environ['RAYON_NUM_THREADS']=os.environ.get('SLURM_CPUS_PER_TASK','2')
    import transformers,tokenizers
    from transformers import AutoTokenizer
    assert tag in TAGS
    z,_=enrollment()
    n=z['suites']['cq']['rows']
    private=BASE/os.environ['SLURM_JOB_ID']
    private.mkdir(exist_ok=True)
    merged=private/'merged.jsonl'
    with merged.open('xb') as f:
        for k in SUITES:
            r=z['suites'][k]
            assert (r['rows'],r['slots'])==(n,31*n)
            path=BASE/z['job']/(k+'.jsonl')
            assert r['sha']==sha(path)
            data=path.read_bytes()
            assert data.endswith(b'\n') and len(data.splitlines())==n
            f.write(data)
    folder=HOME/tag
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/'all.npz'
    if tag in DIRECT:
        tok,config=lm.tokenizer(tag)
        model=json.loads(lm.manifest(tag).read_text())
        assert config==model['tokenizer']
        lm.verify(tag,model)
        x,token=lm.tokenize(tag,tok,merged,GOAL)
    else:
        home=verify(tag,False)
        tok=AutoTokenizer.from_pretrained(home,local_files_only=True,trust_remote_code=False)
        x,token=rm.build(tok,merged,31)
        config=dict(pad=token['pad'])
        assert (x['tokens'][x['offset'][1:]-1]!=config['pad']).all()
    assert x['ref'].shape==(n*len(SUITES),31)
    assert token['unique']==len(x['offset'])-1 and token['slots']==n*31*len(SUITES)
    assert len(np.unique(x['ref']))==token['unique']
    cell={}
    for task,index in rows(x,n).items():
        raw=x['raw'][index]
        cell[task]=dict(distinct=int(len(np.unique(x['ref'][index]))),clipped=int((raw>CAP).sum()),
                        affected=int((raw>CAP).any(1).sum()))
    # A single pointer means the identical same-judge input is scored once,
    # even for responses reused across the C and O generation banks.
    a=folder/'all.tmp.npz'
    np.savez(a,**x)
    if out.exists():
        with np.load(out,allow_pickle=False) as old:assert all(np.array_equal(old[k],v) for k,v in x.items())
        a.unlink()
    else:a.replace(out)
    rec=dict(job=os.environ['SLURM_JOB_ID'],pins=pins(tag),tag=tag,order=SUITES,rows=n,merged=sha(merged),
             tokenizer=config,file=sha(out),token=token,cells=cell,
             versions=[transformers.__version__,tokenizers.__version__])
    rm.atomic(private/target(tag).name,rec)
    merged.unlink()  # transient concatenation, all five inputs remain authenticated
    print('PASS',tag,n,token['unique'],token['tokens'])
if __name__=='__main__':main(sys.argv[1])
