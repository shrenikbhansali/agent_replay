"""Reproduce public corpora. Verify file contents against released tree IDs and our manifest."""
import hashlib
import json
import time
import zipfile
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
META=ROOT/'env'/'datasets.json'
REPOS={
 'poly':('PolyAI-LDN/task-specific-datasets','57ec275d8078af65b7731c2a98be812d844a6d6b',
         ['README.md','LICENSE','banking_data/','nlupp/ontology.json','nlupp/data/','nlupp/README.md']),
 'clinc':('clinc/oos-eval','828f8093932c8fe6ca7936c3d2e52903b1c523de',
          ['README.md','LICENSE','data/data_full.json','data/domains.json']),
 'timely':('kaist-dmlab/TimelyRAG','5213a0c1743f23fd52a258005c3887aaf7e8cd0f',['README.md','datasets.zip'])}

def fetch(url):
    for t in range(4):
        try:
            r=requests.get(url,timeout=(15,40));r.raise_for_status()
            return r.content
        except Exception:
            if t==3:raise
            time.sleep(1+t)

def obtain(pair):
    folder,row=pair
    repo,ref,_=REPOS[folder]
    path=row['path']
    assert not path.startswith('/') and '..' not in Path(path).parts
    dest=ROOT/'external'/folder/path
    dest.parent.mkdir(exist_ok=True,parents=True)
    b=dest.read_bytes() if dest.is_file() else fetch(f'https://raw.githubusercontent.com/{repo}/{ref}/{path}')
    h=hashlib.sha256(b).hexdigest()
    assert len(b)==row['size'] and hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==row['sha']
    assert h==row.get('sha256',h)
    if not dest.exists():dest.write_bytes(b)
    return dict(path=path,size=len(b),sha=row['sha'],sha256=h)

def main():
    old=json.loads(META.read_text()) if META.exists() else {}
    meta={}
    for folder,(repo,ref,allow) in REPOS.items():
        if folder in old:
            assert repo==old[folder]['repo'] and ref==old[folder]['ref']
            files=old[folder]['files']
        else:
            inv=json.loads(fetch(f'https://api.github.com/repos/{repo}/git/trees/{ref}?recursive=1'))
            assert inv['sha']==ref and not inv['truncated']
            files=[r for r in inv['tree'] if r['type']=='blob' and any(r['path'].startswith(x) for x in allow)]
        with ThreadPoolExecutor(4) as pool:rows=list(pool.map(obtain,[(folder,v) for v in files]))
        meta[folder]=dict(repo=repo,ref=ref,files=rows)
        print(folder,ref,len(rows),sum(v['size'] for v in rows))
    if not META.exists():META.write_text(json.dumps(meta,indent=2)+'\n')
    else:assert meta==old
    with zipfile.ZipFile(ROOT/'external/timely/datasets.zip') as z:
        print([(i.filename,i.file_size) for i in z.infolist()][:18])

if __name__=='__main__':main()
