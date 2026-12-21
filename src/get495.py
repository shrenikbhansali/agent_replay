"""Download individual training files only. Validate hub Git or LFS identity before saving."""
from pathlib import Path
import requests,hashlib,json,subprocess,os
ROOT=Path(__file__).resolve().parents[1]
DST=ROOT/'external/cl-data/dialog495'
MIRRORS={'sparc':('2edb21c5a','train.json'),'cosql':('086e752c5','sql_state_tracking/cosql_train.json')}
def fetch(k):
    prefix,file=MIRRORS[k];name='avandar2024/'+k
    base='https://huggingface.co/'
    r=requests.get(base+'api/datasets/'+name,params={'blobs':'true'},timeout=45);r.raise_for_status()
    doc=r.json();rev=doc['sha'];assert rev.startswith(prefix) and doc['id']==name
    [info]=[v for v in doc['siblings']if v['rfilename']==file]
    assert 100000<info['size']<250_000_000
    src=base+'datasets/'+name+'/resolve/'+rev+'/'+file
    p=DST/(k+'_train.json');tmp=DST/(k+'.part')
    if not p.exists():
        h=requests.get(src,stream=True,timeout=75)
        h.raise_for_status()
        with tmp.open('wb')as f:
            for b in h.iter_content(2**20):
                f.write(b);assert f.tell()<=info['size']
    out=p if p.exists()else tmp
    bs=out.read_bytes();assert len(bs)==info['size']
    digest=hashlib.sha256(bs).hexdigest()
    if 'lfs'in info:assert info['lfs']['sha256']==digest
    else:assert hashlib.sha1(b'blob '+str(len(bs)).encode()+b'\0'+bs).hexdigest()==info['blobId']
    assert bs.lstrip()[:1]==b'['
    if out!=p:out.rename(p)
    repo=ROOT/('external/cl-code/taoyds--'+k)
    head=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD']).decode().strip()
    note=dict(authors='Tao Yu et al., 2019',license='https://creativecommons.org/licenses/by-sa/4.0/',
        project='https://yale-lily.github.io/'+k,code='https://github.com/taoyds/'+k+'/tree/'+head,
        mirror=src,revision=rev,size=len(bs),digest=digest,id=info)
    text=json.dumps(note,indent=2,sort_keys=True)+'\n';receipt=DST/(k+'.source.json')
    if receipt.exists():assert receipt.read_text()==text
    else:receipt.write_text(text)
    print(k,rev,len(bs),digest,flush=True)
if __name__=='__main__':
    os.umask(0o077);DST.mkdir(parents=True,exist_ok=True)
    bad=[]
    for k in MIRRORS:
        try:fetch(k)
        except Exception as e:print(k,type(e).__name__,str(e)[:128]);bad.append(k)
    if bad:raise RuntimeError(bad)
