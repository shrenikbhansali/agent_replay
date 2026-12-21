from wmt_inputs import ROOT,PIN,OUT,get
import tarfile,json
from concurrent.futures import ThreadPoolExecutor
FILES=[f'generalMT2023/{lp}/mqm_generalMT2023_{lp}.3ratingsPerSegment.tsv.tar.gz' for lp in ('ende','zhen')]
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:data=dict(zip(FILES,ex.map(get,FILES)))
    p=ROOT/'env/wmt3.json'
    if p.exists():assert json.loads(p.read_text())['files']==data
    else:p.write_text(json.dumps(dict(commit=PIN,files=data),indent=2)+'\n')
    for path in FILES:
        with tarfile.open(OUT/path) as a:
            for e in a:
                print(e.name,e.size)
                if e.isfile():print(a.extractfile(e).readline()[:160])
