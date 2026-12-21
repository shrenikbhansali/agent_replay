"""Public static inputs for sequential classification. Serve pinned manifests on reruns."""
import qa_inventory as inv
import qa_fetch as raw
from stats_io import *
from concurrent.futures import ThreadPoolExecutor
import re

DS=dict(dbpedia='fancyzhx/dbpedia_14',news='fancyzhx/ag_news')
P=ROOT/'env/increment_raw.json'


def pin():
    inv.datasets.clear()
    inv.datasets.update(DS)
    pins=load(P) if P.exists() else {}
    for k in DS:
        if k not in pins:pins[k]=inv.check(k)[1]
    if not P.exists():P.write_text(json.dumps(pins,indent=2)+'\n')
    for k,d in pins.items():print(k,[(f['rfilename'],f['size']) for f in d['files']])
    return pins


if __name__=='__main__':
    raw.PINS=pin()
    if sys.argv[1]=='fetch':
        raw.SOURCES=dict(dbpedia=['dbpedia_14/train','dbpedia_14/test'],news=['data/train','data/test'])
        with ThreadPoolExecutor(2) as pool:list(pool.map(raw.fetch,list(DS)))
