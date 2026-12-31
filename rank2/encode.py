"""Tokenize precommitted question/response pairs, separately from any labels."""
import json,sys,os,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from rank2.acquire import ROOT,sha
from rank2.weights import verify
from v4.style_data import document

BASE=ROOT/'.bench/rank2'
CAP=8192

def sig(x):return sha256(x.tobytes()).hexdigest()

def encode(tok,p,n):
    dialogs=[]; index={}; positions=[];collision=0
    for line in p.open():
        q,answers=json.loads(line)
        assert len(answers)==64
        pos=[]
        for a in answers:
            key=(q,a)
            if key not in index:
                index[key]=len(dialogs)
                dialogs.append(document(tok,q,a))
            pos.append(index[key])
        positions.append(pos)
    assert len(positions)==n
    array=[]; unseen={}; codes=[]
    for k in range(0,len(dialogs),192):
        b=dialogs[k:k+192]
        ids=tok(b,return_attention_mask=False,truncation=False,padding=False)['input_ids']
        assert tok(b[0])['input_ids']==ids[0]
        for z in ids:
            assert len(z)>0
            if tok.bos_token_id is not None:
                assert z[:2]!=[tok.bos_token_id]*2
            assert z[-1]!=tok.pad_token_id
            x=np.asarray(z,dtype='<i4')
            key=sig(x)
            if key in unseen:
                assert np.array_equal(x,array[unseen[key]])
                collision+=1
            else:
                unseen[key]=len(array);array.append(x)
            codes.append(unseen[key])
    ref=np.asarray(codes,np.int32)[np.asarray(positions)]
    lengths=np.asarray(list(map(len,array)),np.int64)
    offset=np.r_[np.int64(0),lengths.cumsum()]
    packed=np.concatenate(array)
    assert len(packed)==offset[-1] and len(np.unique(ref))==len(array)
    info=dict(rows=n,slots=n*64,distinct_text=len(dialogs),unique_token_inputs=len(array),
        max_tokens=int(lengths.max()),over_cap=int((lengths>CAP).sum()),
        rows_over_cap=int((lengths[ref]>CAP).any(1).sum()),total=int(offset[-1]),collision=collision)
    return dict(ref=ref,offset=offset,tokens=packed),info

def main(tag):
    from transformers import AutoTokenizer
    home=verify(tag,False)
    tok=AutoTokenizer.from_pretrained(home,local_files_only=True,trust_remote_code=False)
    config=json.loads((home/'config.json').read_text())
    assert tok.pad_token_id==config['pad_token_id'] and config['max_position_embeddings']>=CAP
    sources=json.loads((ROOT/'rank2/evidence/bank.json').read_text())
    target=BASE/'encoded'/tag
    target.mkdir(parents=True,exist_ok=True)
    meta={}
    for file,rec in sources.items():
        before=time.monotonic()
        p=BASE/'bank'/file
        assert sha(p)==rec['sha256']
        name=p.stem
        arrays,info=encode(tok,p,rec['rows'])
        out=target/(name+'.npz')
        if out.exists():
            with np.load(out,allow_pickle=False) as cached:
                for k,x in arrays.items(): assert np.array_equal(x,cached[k])
        else:
            tmp=target/(name+'.tmp.npz')
            np.savez(tmp,**arrays)
            tmp.replace(out)
        meta[name]=dict(**info,inputs=rec['sha256'],arrays={k:sig(x) for k,x in arrays.items()})
        print(name,info,'seconds',round(time.monotonic()-before,1),flush=True)
    lock=BASE/os.environ['SLURM_JOB_ID']/f'{tag}_bank.json'
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps(meta,indent=2)+'\n')
    print('COMPLETE',tag)
if __name__=='__main__':main(sys.argv[1])
