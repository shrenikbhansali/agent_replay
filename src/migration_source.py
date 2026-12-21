"""Fetch public evaluation inputs at pinned revisions. Data only."""
from stats_io import *
import qa_fetch
import qa_inventory
from concurrent.futures import ThreadPoolExecutor
repos={'mmlu':'cais/mmlu','mmlupro':'TIGER-Lab/MMLU-Pro','gsm':'openai/gsm8k','svamp':'ChilleD/SVAMP'}
file=ROOT/'env/migration_raw.json'
if __name__=='__main__':
    if not file.is_file():
        qa_inventory.datasets.update(repos)
        with ThreadPoolExecutor(3) as pool:
            pins=dict(pool.map(qa_inventory.check,repos))
        assert all(d['license'] in ('mit',['mit']) for d in pins.values())
        file.write_text(json.dumps(pins,indent=2)+'\n')
    pins=load(file)
    for key,d in pins.items():
        print(key,[(r['rfilename'],r['size']) for r in d['files'] if (r['rfilename'].startswith(('all/','data/','main/','default/','test')) and 'test' in r['rfilename'])])
    if len(sys.argv)>1:
        qa_fetch.PINS=pins
        qa_fetch.SOURCES.update(mmlu='all/test',mmlupro='data/test',gsm='main/test',svamp='data/test')
        for k in sys.argv[1:]:qa_fetch.fetch(k)
