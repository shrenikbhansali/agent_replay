"""Identify immutable public checkpoints and held-out QA inputs. Never import Hub code."""
from stats_io import *
from concurrent.futures import ThreadPoolExecutor
import requests
import re

models=dict(olmo1s='allenai/OLMo-2-0425-1B-SFT',olmo1d='allenai/OLMo-2-0425-1B-DPO',
            olmo7s='allenai/OLMo-2-1124-7B-SFT',olmo7d='allenai/OLMo-2-1124-7B-DPO')
datasets=dict(hellaswag='Rowan/hellaswag',arc='allenai/ai2_arc',openbook='allenai/openbookqa',
              winogrande='allenai/winogrande',boolq='google/boolq',glue='nyu-mll/glue')


def check(k):
    kind='models' if k in models else 'datasets'
    repo=(models if k in models else datasets)[k]
    url=f'https://huggingface.co/api/{kind}/{repo}?blobs=true'
    resp=requests.get(url,timeout=35)
    resp.raise_for_status()
    rec=resp.json()
    assert rec['id']==repo and not rec['gated'] and not rec['private']
    d=dict(kind=kind,repo=repo,license=rec.get('cardData',{}).get('license'),revision=rec['sha'],files=rec['siblings'])
    info=[(u['rfilename'],u.get('size',0)) for u in rec['siblings'] if re.search('validation|test|safetensors|README.md',u['rfilename'])]
    print(k,d['revision'],d['license'],str(info)[:720],flush=True)
    return k,d


if __name__=='__main__':
    path=ROOT/'env'/'qa_raw.json'
    if path.exists():pins=load(path)
    else:pins={}
    def process(k):
        try:return check(k)
        except Exception as exc:
            print('FAILED',k,repr(exc)[:140]);return k,None
    with ThreadPoolExecutor(3) as pool:
        for k,v in pool.map(process,[x for x in [*models,*datasets] if x not in pins]):
            if v:pins[k]=v
    path.write_text(json.dumps(pins,indent=2)+'\n')
