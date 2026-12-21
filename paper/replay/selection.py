"""Certify the retrospective composition of all-success archives."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def make(rows,item):
    values=[]
    for source,label in [('835','STE, list'),('843','STE, order'),('A','ALFWorld')]:
        for m in '71':
            path=f'877/{source}-{m}-123/effects.csv'
            p=ROOT/'results'/'program'/path
            doc=json.loads((p.parent/'checked.json').read_text())
            assert doc['effects']==hashlib.sha256(p.read_bytes()).hexdigest()
            for f,s in doc['files'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==s
            sets=rows(path)
            part='all'if source=='A'else'earlier'
            x=item(sets,part=part,history='XY');b=item(sets,part=part,history='B')
            n=int(x['rows'])
            assert n==(504 if source=='A'else 576)*6
            assert sum(int(x[f'n{j}'])for j in range(5))==n
            assert sum(j*int(x[f'n{j}'])for j in range(5))==int(x['accepted'])
            assert abs(int(x['accepted'])/(4*n)-float(x['keep']))<1.e-10
            assert abs((1-int(x['n0'])/n)-float(x['coverage']))<1.e-10
            raw=float(x['raw'])+.5;gain=float(x['independent'])
            assert abs(raw*int(x['accepted'])-round(raw*int(x['accepted'])))<1.e-7
            if source=='835'and m=='7':
                assert round(100*4*float(x['raw'])*float(x['keep']),2)==9.98
            terms=[float(x['keep']),float(x['coverage']),raw,raw-gain]
            values.append(label+' & '+m+'B & '+' & '.join('%.2f'%(100*v)for v in terms)+
                          r' & $%.2f\ [%.2f,%.2f]$ & %.2f & %.2f \\'%
                          (100*gain,100*float(x['independent_lo']),100*float(x['independent_hi']),
                           100*float(x['absolute']),100*float(b['absolute'])))
    (HERE/'tables'/'selected.tex').write_text('\n'.join(values)+'\n')
