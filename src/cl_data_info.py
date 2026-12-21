"""Public Hub manifest for candidate transfer data. No remote dataset scripts."""
import json,requests,re,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'external'/'cl-data'
DEST.mkdir(exist_ok=True)
def info(repo):
    assert re.fullmatch(r'[\w.-]+/[\w.-]+',repo)
    f=DEST/(repo.replace('/','--')+'.json')
    if not f.is_file():
        url='https://huggingface.co/api/datasets/'+repo+'?blobs=true'
        r=requests.get(url,timeout=35)
        if r.status_code!=200:print(repo,r.status_code,flush=True);return
        cfg=r.json()
        p=dict(repo=repo,rev=cfg['sha'],files=cfg['siblings'],card=cfg.get('cardData',{}))
        f.write_text(json.dumps(p,indent=2)+'\n')
    d=json.loads(f.read_text())
    files=d['files']
    print(repo,d['rev'][:7],d['card'].get('license'),len(files),sum(x.get('size',0) for x in files)//1_000_000,'MB',', '.join(x['rfilename'] for x in files[1:6])[:135],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(3)as e:list(e.map(info,sys.argv[1:]))
