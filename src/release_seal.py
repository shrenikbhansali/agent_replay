"""Verify old training checkpoints, panels, protocol, and both deployment modes."""
from release import *


def seal():
    decisions()
    meta=load(BASE/'tokens.json')
    original=load(BASE/'pool.json')
    assert original['notes']==digest(NOTE) and original['code']==digest(ROOT/'src/release_extract.py')
    assert original['definitions']==digest(ROOT/'src/release.py')
    assert meta['source']==digest(BASE/'pool.json') and meta['code']==digest(ROOT/'src/release_tokens.py')
    assert meta['panels']==digest(RESULT/'panels.csv')
    sources={}
    for sid,triple in enumerate(STREAMS):
        path=trained(sid)
        cfg=load(path/'complete.json')
        assert cfg['tag']==inc.name(*triple) and cfg['sid']==sid and cfg['stage']=='first'
        snap={}
        for name in inc.SNAPS:
            check=digest(path/name/'adapter/adapter_model.safetensors')
            assert check==cfg['adapter'][name]
            snap[name]=check
        assert digest(path/'code/lmcore.py')==digest(ROOT/'src/lmcore.py')
        sources[str(sid)]=dict(folder=path.name,complete=digest(path/'complete.json'),snap=snap)
    launch=dict(decision=digest(NOTE),trained=sources,inputs=meta['files'],
          code={f:digest(ROOT/'src'/f) for f in CODE},panels=digest(BASE/'tokens.json'),
          seal=digest(__file__),prices=[1,1,1],seeds=SEED,n=N)
    for task in range(2):
        d=taskdata(task,launch)
        assert np.all((d['key']>=inc.START[task])&(d['key']<inc.STOP[task]))
        assert len(np.unique(d['pos']))==N
    print('launch',stamp(SETUP,launch))


if __name__=='__main__':seal()
