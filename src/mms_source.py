"""Read only public text and JSON records from a pinned Hub snapshot."""
from cl_data_info import DEST
from model_fetch import digest,CURL
import re,json,subprocess
BASE=DEST/'skills'/'mms'
HUB=DEST/'zixianma--mms.json'
def fetch(name):
    assert name in ('README.md','test_human_verified.json','test_human_verified_filtered.json','test_raw.json')
    h=json.loads(HUB.read_text());BASE.mkdir(exist_ok=True)
    assert h['rev']=='e9cb0112a0a88788fc7559e27cdf40646f30ad3f'and h['repo']=='zixianma/mms'
    rec=next(x for x in h['files']if x['rfilename']==name)
    dst=BASE/name
    f=dst if dst.is_file()else BASE/(name+'.partial')
    if f!=dst:subprocess.run(CURL+['--output',str(f),f"https://huggingface.co/datasets/{h['repo']}/resolve/{h['rev']}/{name}"],check=True)
    h1,h2=digest(f)
    assert rec['size']==f.stat().st_size
    if 'lfs'in rec:assert rec['lfs']['sha256']==h2
    else:assert rec['blobId']==h1
    if f!=dst:f.replace(dst)
    print(name,rec['size'],h2,flush=True)
if __name__=='__main__':
    for s in ('README.md','test_human_verified.json','test_human_verified_filtered.json'):fetch(s)
