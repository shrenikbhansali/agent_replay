"""Check sealed proof digests and export field-level statistics only."""
from pathlib import Path
import json,shutil,sys
from statistics import median
from rank2.source_transfer import ROOT,sha

def collect(job):
    base=ROOT/'.bench/rank2'
    p=base/job
    log,=(base/'logs').glob(f'*-{job}.log')
    assert f'COMPLETE {job}' in log.read_text()
    dest=ROOT/'rank2/evidence/shape'
    dest.mkdir(exist_ok=True)
    for src in p.glob('*_audit.json'):
        q=json.loads(src.read_text())
        assert q['code']==sha(ROOT/'rank2/shape_verify.py') and q['shape']==sha(ROOT/'rank2/shape.py')
        for name,d in q['records'].items():
            x=base/d['source_job']/f'{name}_shape.json'
            assert sha(x)==d['sha'] and d['endpoints']>0
            shutil.copyfile(x,dest/x.name)
        print(src.name,sum(a['endpoints'] for a in q['records'].values()))
        shutil.copyfile(src,dest/src.name)
def summarize(folder):
    src=folder.parent/'census'
    fields={p.name.removesuffix('_shape.json'):json.loads(p.read_text()) for p in folder.glob('*_shape.json')}
    census={n:json.loads((src/f'{n}_census.json').read_text()) for n in fields}
    assert len(fields)==16
    for kind in ('pair','powers','exchange','short','powers_noisy','short_noisy'):
        def allrows(tag):
            for name,z in fields.items():
                d=census[name]['bands']
                for i,r in enumerate(z['records'][kind]['rows']):
                    if tag in r['shapes']:yield r['shapes'][tag],d['individual'][0][i],d['global_max'][0]
        for tag in ['box','monotone','rise10','actual']:
            rows=list(allrows(tag))
            if not rows:continue
            yes=[(d,p,g) for d,p,g in rows if d['compatible']]
            print(kind,tag,len(rows),len(yes),'contains',sum(r['contains_profile'] for r,p,g in yes),
                'covers',sum(r['covers'] for r,p,g in yes),
                'med end,worst',*[round(100*median(r[a] for r,p,g in yes),4) for a in ['end','worst']],
                'exceeds',sum(r['worst']>p for r,p,g in yes),sum(r['worst']>g for r,p,g in yes))
if __name__=='__main__':
    if len(sys.argv)>1:
        for job in sys.argv[1:]:collect(job)
    else:summarize(ROOT/'rank2/evidence/shape')
