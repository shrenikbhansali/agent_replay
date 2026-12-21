"""Pin exactly the 32 train-only enterprise tool shards from Appendix C."""
import hashlib,json,os,sys,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'external/cl-code/evo698'
REV='6c2c2d9af15b12b678940ad4e23f976cdb85b150'
DOC=ROOT/'notes/699_pre.md'
REPO='ZixuanKe/evovling_tools'
PLAN={'calendar':([12,4,2],[17,24,28]),'csm':([5,7,9,10],[25,35,46,61]),
      'drive':([13,4,2],[22,28,36]),'email':([1,3,3,5,6,3],[12,22,32,43,54,64]),
      'hr':([4,5,11,9,1],[23,36,48,62,66]),'hybrid':([10,5,4,8],[82,107,132,163]),
      'itsm':([20,5,5],[39,49,64]),'teams':([9,4,3,2],[25,33,42,50])}
def records():
    meta=json.loads((BASE/'tools.json').read_bytes())
    assert meta.get('id')==REPO and meta['sha']==REV
    layers={r['path']:r for r in json.loads((BASE/'tree.json').read_bytes())}
    seen=0
    for domain,(count,width)in PLAN.items():
        for i,(n,k)in enumerate(zip(count,width,strict=True)):
            rel='eog/'+domain+'/v'+str(i+1)+'/train.jsonl'
            assert rel in {r['rfilename'] for r in meta['siblings']}
            entry=layers[rel]
            assert entry['type']=='file'and 0<entry['size']<3000000 and 'lfs' not in entry
            out=BASE/'train'/(domain+'_'+str(i+1)+'.jsonl')
            seen+=1
            yield domain,i+1,n,k,rel,out,entry
    assert seen==32
def verify(blob,entry):
    assert len(blob)==entry['size']
    assert hashlib.sha1(b'blob '+str(len(blob)).encode('ascii')+b'\0'+blob).hexdigest()==entry['oid']
    return hashlib.sha256(blob).hexdigest()
def fetch():
    fields=set();count=0
    for d,i,n,k,rel,p,e in records():
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            url=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{rel}'
            blob=subprocess.check_output(['curl','--fail','--location','--silent','--show-error','--max-time','45','--retry','3',url])
            verify(blob,e)
            with p.open('xb')as f:f.write(blob)
        raw=p.read_bytes();stamp=verify(raw,e)
        lines=raw.splitlines();count+=len(lines)
        row=json.loads(lines[0]);fields.add(tuple(sorted(row.keys())))
        print(d,i,n,len(lines),k,stamp[:10],flush=True)
    print('total',count,fields)
if __name__=='__main__':
    os.umask(0o077);fetch()

