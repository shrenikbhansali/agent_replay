"""Check every milestone, exposure and signature before paid evaluation."""
from ms import *
import stats_io as io
import sys

def fit(sid,prep,rows):
    path=trained(sid)
    cfg=load(path/'complete.json')
    hashes=load(path/'hashes.json')
    assert cfg['code']==digest(path/'hashes.json')
    assert all(hashes[p]==digest(ROOT/'src'/p) for p in FIT_SRC)
    assert cfg['data']==digest(PREP)==hashes[PREP.name]
    assert hashes[NOTE.name]==digest(NOTE)
    for k,v in identifiers(sid).items():assert cfg[k]==v
    task,model,seed=STREAMS[sid]
    env=load(path/'environment.json')
    assert gpu(sid) in env['gpu'].lower() and env['model']==load(ROOT/f'env/{model}.json')
    assert env['rank']==8 and env['target']=='all' and env['seed']==seed
    assert cfg['model_info']==prep['models'][model]
    data=taskdata(sid,'train',prep)
    assert data['letters'].tolist()==env['ids']
    x=data[f'index_0_{seed}'].reshape(480,16)
    y=data[f'index_1_{seed}'].reshape(256,16)
    z=data[f'replay_{seed}'].reshape(256,4)
    for group,langs,n in [(x,OLD,384),(y,NEW,1024)]:
        loc=data['lang'][group]
        for lang in langs:assert (loc==LANGS.index(lang)).sum()==n
    assert np.isin(z,x).all() and len(np.unique(z))==z.size
    for name,seq in zip(('old','sequential','rehearsal'),(x,y,np.c_[y,z])):
        v=cfg['parts'][name]
        info=restore(path/name/'summary.npz',v['optimizer'])
        assert np.array_equal(seq,info['examples'])
        assert v['n']==seq.size and v['steps']==len(seq)
        assert v['train']==int(data['length'][seq].sum())
        assert np.all(np.isfinite(info['values']))
        assert info['values'].shape==(len(seq),2)
        rows.append(dict(**identifiers(sid),model_size=int(env['tunable']),device=env['gpu'],
                        run=path.name,snap=name,**v,first=float(info['values'][:32,0].mean()),
                        last=float(info['values'][-32:,0].mean())))
    for name in SNAPS:assert cfg['adapters'][name]==digest(path/name/'adapter/adapter_model.safetensors')
    print('verified',sid,path.name,cfg['device'])
    return dict(folder=path.name,complete=digest(path/'complete.json'),snap=cfg['adapters'])


def check(part=False):
    decisions()
    prep=load(PREP)
    assert prep['protocol']==digest(NOTE)
    for p,h in prep['code'].items():assert digest(ROOT/'src'/p)==h
    sources={};rows=[]
    for sid in range(len(STREAMS)):
        if part and not list((ROOT/'runs').glob(f'{fitname(sid)}_*/complete.json')):continue
        sources[sid]=fit(sid,prep,rows)
    if part:return
    RESULT.mkdir(parents=True,exist_ok=True)
    assert not SETUP.exists()
    for h,p in [(v,BASE/p) for p,v in prep['files'].items()]:assert digest(p)==h
    io.write('multilingual/training.csv',rows)
    io.write('multilingual/preprocessing.csv',prep['encoding'])
    io.write('multilingual/exclusions.csv',prep['train'])
    signed=dict(prep=digest(PREP),decision=digest(NOTE),trained=sources,
                code={p:digest(ROOT/'src'/p) for p in CODE},seal=digest(__file__),
                inference=digest(ROOT/'notes/98_permutation_intervals.md'),
                interval={p:digest(ROOT/'src'/p) for p in ['stop_cdf.cpp','stop_ci.py']})
    print('ready',stamp(SETUP,signed))

if __name__=='__main__':check('--partial' in sys.argv)
