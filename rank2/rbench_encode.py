"""Encode fixed two-turn inputs. No grade arrays available through this reader."""
from pathlib import Path
import os,sys,json,time
import numpy as np
from rank2.weights import verify
from rank2.encode import sig,document,BASE,CAP
from rank2.acquire import ROOT,sha

PLAN=ROOT/'prereg/rank2_rbench_scoring.md'
BANK=ROOT/'rank2/evidence/rbench_bank.json'
HOME=BASE/'routes/encoded'

def source():
    data=json.loads(BANK.read_text())
    assert data['plan']==sha(PLAN) and data['code']==sha(ROOT/'rank2/rbench_bank.py')
    assert data['source']==sha(ROOT/'rank2/evidence/rbench_stage.json')
    return data

def atomic(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def build(tok,path,t):
    offset=[0];ref=[];arr=[];raw=[];seen={};look={}
    text=[];indices=[]
    def transform():
        encoded=tok(text,return_attention_mask=False,truncation=False,padding=False)['input_ids']
        assert tok(text[0])['input_ids']==encoded[0]
        out=[]
        for ids in encoded:
            if tok.bos_token_id is not None:assert ids[:2]!=[tok.bos_token_id]*2
            assert ids and ids[-1]!=tok.pad_token_id
            n=len(ids)
            keep=ids[:3072]+ids[-5120:] if n>CAP else ids
            a=np.asarray(keep,dtype='<i4')
            key=sig(a)
            if key not in seen:
                seen[key]=len(arr)
                arr.append(a)
                offset.append(offset[-1]+len(a))
            else:assert np.array_equal(a,arr[seen[key]])
            out.append((seen[key],n))
        return out
    with path.open() as inp:
        for i,line in enumerate(inp):
            prompt,answers=json.loads(line)
            assert len(answers)==t and isinstance(prompt,str)
            if (i+1)*t%10000<t:print('encoded',i+1,flush=True)
            dialogs=[]
            for a in answers:
                k=(prompt,a)
                if k not in look:
                    look[k]=len(look)
                    text.append(document(tok,prompt,a))
                    if len(text)>=128:
                        indices.extend(transform());text.clear()
                dialogs.append(look[k])
            ref.append(dialogs)
    if text:indices.extend(transform())
    ntexts=len(look)
    look.clear()
    mapping=np.asarray(indices,dtype=np.int32)[ref]
    ref=mapping[:,:,0].copy();raw=mapping[:,:,1].copy()
    tokens=np.concatenate(arr)
    assert len(raw)==len(ref) and (np.diff(offset)[ref]==np.minimum(raw,CAP)).all()
    assert offset[-1]==len(tokens) and tokens.max()<len(tok)+2048
    x=dict(ref=ref,raw=raw,tokens=tokens,offset=np.array(offset,dtype=np.int64))
    info=dict(rows=len(ref),slots=ref.size,templates=ntexts,unique=len(arr),tokens=len(tokens),
        raw_max=int(raw.max()),max=int(np.diff(offset).max()),truncated=int((raw>CAP).sum()),
        affected=int((raw>CAP).any(1).sum()),pad=int(tok.pad_token_id),sig={k:sig(v) for k,v in x.items()})
    return x,info

def header(tag):
    return dict(tag=tag,source=sha(BANK),plan=sha(PLAN),code=sha(Path(__file__)),
        template=sha(ROOT/'src/v4/style_data.py'),lock=sha(ROOT/f'rank2/evidence/{tag}_lock.json'))

def load(tag,s):
    dest=HOME/tag
    f=dest/(s+'.npz')
    log=json.loads((dest/(s+'.json')).read_text())
    assert header(tag)==log['meta'] and log['suite']==s and sha(f)==log['file']
    with np.load(f) as data:x=dict(data)
    info=log['tokens']
    assert info['sig']=={k:sig(v) for k,v in x.items()}
    assert (np.diff(x['offset'])[x['ref']]==np.minimum(x['raw'],CAP)).all()
    return x,log

def main(tag,*args):
    os.environ['RAYON_NUM_THREADS']=os.environ.get('SLURM_CPUS_PER_TASK','2')
    from transformers import AutoTokenizer
    z=source()
    root=verify(tag,False)
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    c=json.loads((root/'config.json').read_text())
    assert tok.pad_token_id==c.get('pad_token_id',tok.pad_token_id) and tok.pad_token_id<c['vocab_size']
    assert c['max_position_embeddings']>=CAP==8192
    dest=HOME/tag;dest.mkdir(exist_ok=True,parents=True)
    for s in args or list(z['suites']):
        start=time.monotonic()
        r=z['suites'][s];record=dest/(s+'.json');out=dest/(s+'.npz')
        if not record.exists():
            file=BASE/z['job']/(s+'.jsonl')
            assert sha(file)==r['sha']
            x,info=build(tok,file,len(r['systems']))
            assert info['rows']==r['rows'] and info['slots']==r['slots']
            assert int(x['tokens'].max())<c['vocab_size']
            tmp=out.with_suffix('.tmp.npz')
            np.savez(tmp,**x);tmp.replace(out)
            atomic(record,dict(job=os.environ['SLURM_JOB_ID'],meta=header(tag),suite=s,
                tokens=info,file=sha(out)))
        x,rec=load(tag,s)
        v=rec['tokens']
        print('PASS',tag,s,v['slots'],v['unique'],v['tokens'],v['truncated'],v['affected'],
            round(time.monotonic()-start,1),flush=True)
        del x
    print('COMPLETE',os.environ['SLURM_JOB_ID'])
if __name__=='__main__':main(*sys.argv[1:])
