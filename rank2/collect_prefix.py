"""Post-job consistency checks. Use only following scheduler and completion log checks."""
import sys, json, math, shutil
from pathlib import Path
from rank2.verify_prefix import digest
def check(path,nfiles):
    paths=sorted(path.glob('*_prefix.json'))
    assert len(paths)==nfiles
    for p in paths:
        z=json.loads(p.read_text())
        assert str(z['job'])==p.parent.name
        panel=z['task']+'_'+z['role']
        raw=Path('rank2/evidence/inverse')/(panel+'_bands.json')
        assert z['source']==json.loads(raw.read_text())['source']
        if 'verified' in z:
            cert=z['verified'];proof=json.loads(p.with_name(p.name.replace('prefix','proof')).read_text())
            assert digest(proof)==cert['sha256']
            assert len(proof)==cert['j'] and cert['source']==z['source']
            bands=cert['bands']
            assert min(int(b[0])-int(a[1]) for a,b in zip(bands,bands[1:]))==int(cert['min_gap_num'])>0
            assert int(cert['min_gap_num'])/int(cert['d'])==cert['min_gap']
            assert max(row[2] for row in bands)==cert['max_cells']
            assert all(max((min(k,cert['t']-k) for _,k in act),default=0)<=z['h'] for band in proof for act in band)
            a=max(cert['max_abs_departure'][str(i)] for i in cert['anchors'])
            assert a<10**(-2-cert['digits'])
            print(p.stem,cert['max_cells'],round(cert['min_gap']*100,6),round(a*100,8))
        else:print(p.stem,'no witness')
        shutil.copy(p,'rank2/evidence/prefix')
if __name__=='__main__':
    for pair in sys.argv[1:]:
        name,count=pair.split('/')
        check(Path('.bench/rank2')/name,int(count))
