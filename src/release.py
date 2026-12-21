"""Fixed-control definitions for public benchmark audits in note 89."""
from sent import ROOT,load,digest,stamp,restore
from pathlib import Path
import numpy as np
import gzip,hashlib,json
import inc
import panel_fifty as pf

NOTE=ROOT/'notes/89_release_pre.md'
BASE=ROOT/'external/release-v1'
SEED=890011
WIDTH=264
BLOCK=64
N=pf.N
SETUP=BASE/'launch.json'
COMMIT=BASE/'committed.json'
ORIGINAL=inc.DEST
RESULT=ROOT/'results/release'
SNAPS=('sequential','rehearsal','cold','old')
PHASES=('paid','validation')
CODE=('release.py','release_worker.py','lmcore.py','reload.py','inc.py','sent.py','stats_io.py','panel_fifty.py')
SETS=inc.SETS
STREAMS=inc.CASES


def decisions():
    for line in NOTE.read_text().splitlines():
        pieces=line.split()
        if len(pieces)==2 and len(pieces[0])==64:
            assert digest(ROOT/pieces[1])==pieces[0],pieces


def trained(sid):
    tag=inc.name(*STREAMS[sid])
    path,=[p.parent for p in (ROOT/'runs').glob(f'inc2_first_{tag}_*/complete.json')]
    return path


def identifiers(sid):
    task,model,seed=STREAMS[sid]
    return dict(sid=sid,task=task,dataset=SETS[task],model=model,seed=seed)


def worker(phase,sid,part):
    assert phase in PHASES and part in [0,1]
    return f'release_{phase}_{sid}_{part}'


def key(x):
    return hashlib.sha256(x.encode('utf8')).hexdigest()


def row_hash(x):
    return hashlib.sha256(np.asarray(x,dtype='<i4').tobytes()).hexdigest()


def taskdata(task,manifest=None):
    if manifest is None:manifest=load(SETUP)
    d=restore(BASE/f'inputs_{task}.npz',manifest['inputs'][str(task)])
    assert d['x'].shape==(N,WIDTH) and len(d['key'])==N
    assert d['length'].max()<=WIDTH and d['length'].min()>0
    return d


def generator(sid,branch):
    return pf.requests(np.random.default_rng([SEED,1,sid,branch]),2)


def snapshot(phase):
    assert phase in PHASES
    return SETUP if phase=='paid' else COMMIT
