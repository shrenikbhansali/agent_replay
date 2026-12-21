"""Fetch only a pinned public WebShop index and authors' stated Pyserini wheel."""
from pathlib import Path
import subprocess,hashlib,sys,json,os,re,concurrent.futures
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'external/cl-data/shop506'
REV='2f4002b36dcb3c8fae8f001d72302bc42b950d86'
BASE='https://huggingface.co/datasets/Zoe-Mango/Vis-Skill-Dataset/resolve/'+REV+'/'
SUB='webshop/search_engine/indexes/'
def validate(f,r):
    assert f.is_file() and not f.is_symlink()and f.stat().st_size==r['size'],f.name
    sha=hashlib.sha256()
    git=hashlib.sha1(('blob %d\0'%r['size']).encode())if 'lfs'not in r else None
    with f.open('rb')as fi:
        for block in iter(lambda:fi.read(1<<20),b''):
            sha.update(block)
            if git is not None:git.update(block)
    if git is not None:assert git.hexdigest()==r['blobId'],f.name
    else:assert sha.hexdigest()==r['lfs']['sha256'],f.name
    return sha.hexdigest()
def retrieve(job):
    target,url,r=job
    assert url.startswith((BASE,'https://files.pythonhosted.org/'))
    if target.exists():
        d=validate(target,r)
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        part=target.with_suffix(target.suffix+'.tmp')
        subprocess.run(['curl','--fail','--silent','--show-error','--location','--retry','3','--max-time','650',
            '--proto','=https','--proto-redir','=https','--output',str(part),url],check=True)
        d=validate(part,r);part.rename(target)
    print(d,str(target.relative_to(DATA)),flush=True)
def files():
    z=json.loads((DATA/'meta.json').read_text())
    assert z['sha']==REV
    l=[r for r in z['siblings']if r['rfilename'].startswith(SUB)]
    assert len(l)==18 and sum(r['size']for r in l)==3573488705
    for r in l:
        p=r['rfilename'];f=p[len(SUB):];assert re.fullmatch(r'[_A-Za-z0-9]+(?:\.[a-z]+)?',f)
        yield DATA/'indexes'/f,BASE+p,r
    [w]=[u for u in json.loads((DATA/'pyserini.json').read_text())['urls']if u['filename']=='pyserini-0.17.0-py3-none-any.whl']
    yield DATA/w['filename'],w['url'],dict(size=w['size'],lfs=w['digests'])
if __name__=='__main__':
    os.umask(0o077)
    with concurrent.futures.ThreadPoolExecutor(3)as q:list(q.map(retrieve,files()))
