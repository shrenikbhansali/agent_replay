"""Retrieve only public expert MQM ratings from the pinned Google research repository."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'external'/'wmt'
PIN='29acd6999aaea3586378c9dcb58d8cc4820cede3'
BASE='https://raw.githubusercontent.com/google/wmt-mqm-human-evaluation/'+PIN+'/'
FILES=['README.md','LICENSE']+[f'generalMT2024/mqm_generalMT2024_{lp}.tsv' for lp in ('ende','enes','jazh')]
FILES+=[f'generalMT2023/{lp}/mqm_generalMT2023_{lp}.tsv' for lp in ('ende','zhen')]
FILES+=[f'generalMT2022/{lp}/mqm_generalMT2022_{lp}.tsv' for lp in ('ende','zhen')]
def get(path):
    source=BASE+path
    p=OUT/path
    if not p.is_file():
        p.parent.mkdir(parents=True,exist_ok=True)
        r=requests.get(source,timeout=140)
        r.raise_for_status()
        assert len(r.content)>1000
        p.write_bytes(r.content)
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    print(path,p.stat().st_size,digest)
    return dict(url=source,bytes=p.stat().st_size,sha256=digest)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as ex:data=dict(zip(FILES,ex.map(get,FILES)))
    p=ROOT/'env/wmt.json'
    if p.exists():assert json.loads(p.read_text())['files']==data
    else:p.write_text(json.dumps(dict(commit=PIN,files=data),indent=2)+'\n')
