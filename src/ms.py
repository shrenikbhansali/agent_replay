"""Definitions frozen for the paid multilingual study, note 97."""
from sent import ROOT,load,digest,stamp,restore
from massive_data import OUT as BASE,SHA
from pathlib import Path
import numpy as np
import json,string,hashlib
import four_round as design

NOTE=ROOT/'notes/97_multilingual_pre.md'
SEED=970011
MODELS=('smol17','zd')
SEEDS=(11,23,47)
N=50_000
NEWN=4*2974
WIDTH=216
BLOCK=64
OLD='ar-SA de-DE el-GR en-US es-ES fr-FR he-IL hi-IN id-ID it-IT ja-JP ko-KR nl-NL pt-PT ru-RU sv-SE th-TH tr-TR vi-VN zh-CN'.split()
NEW='fa-IR nb-NO ro-RO sw-KE'.split()
LANGS=sorted(OLD+NEW)
LABELS=(
    ('Arabic','German','Greek','English','Spanish','Persian','French','Hebrew','Hindi','Indonesian','Italian',
     'Japanese','Korean','Norwegian','Dutch','Portuguese','Romanian','Russian','Swedish','Swahili','Thai',
     'Turkish','Vietnamese','Chinese'),
    tuple(sorted('calendar play qa email iot general weather transport lists news recommendation datetime social alarm music audio takeaway cooking'.split())))
assert LANGS=='ar-SA de-DE el-GR en-US es-ES fa-IR fr-FR he-IL hi-IN id-ID it-IT ja-JP ko-KR nb-NO nl-NL pt-PT ro-RO ru-RU sv-SE sw-KE th-TH tr-TR vi-VN zh-CN'.split()
SETS=('language','scenario')
STREAMS=tuple((task,model,seed) for model in MODELS for seed in SEEDS for task in range(2))
SNAPS=('sequential','rehearsal','early','old')
PHASES=('paid','validation')
PREP=BASE/'data.json'
SETUP=BASE/'launch.json'
COMMIT=BASE/'committed.json'
RESULT=ROOT/'results/multilingual'
CODE=('ms.py','ms_worker.py','lmcore.py','reload.py','four_round.py','sent.py','massive_data.py')
PROMPT='Which {} best describes the following request? Select one letter.\n'
SUFFIX='\nAnswer:'
FIT_SRC=('ms.py','ms_fit.py','lmcore.py','reload.py','four_round.py','sent.py','massive_data.py')


def prefix(task):
    return PROMPT.format(SETS[task])+'\n'.join(
        f'{string.ascii_uppercase[i]}. {label}' for i,label in enumerate(LABELS[task]))+'\nRequest: '


def options(model,task):
    # SentencePiece automatically adds a word-boundary prefix when encoding
    # a letter in isolation. All continuations are " A", " B", ... in context.
    return tuple(('' if model=='zd' else ' ')+c for c in string.ascii_uppercase[:len(LABELS[task])])


def decisions():
    for line in NOTE.read_text().splitlines():
        pieces=line.split()
        if len(pieces)==2 and len(pieces[0])==64:assert digest(ROOT/pieces[1])==pieces[0],pieces


def identifiers(sid):
    task,model,seed=STREAMS[sid]
    return dict(sid=sid,task=task,dataset=SETS[task],model=model,seed=seed)


def gpu(sid):
    task,model,seed=STREAMS[sid]
    return ('h100','h200')[(SEEDS.index(seed)+task+MODELS.index(model))%2]


def row_hash(x):
    return hashlib.sha256(np.asarray(x,dtype='<i4').tobytes()).hexdigest()


def fitname(sid):return f'ms_fit_{sid}'


def trained(sid):
    path,=[p.parent for p in (ROOT/'runs').glob(f'{fitname(sid)}_*/complete.json')]
    return path


def worker(phase,sid,part):
    assert phase in PHASES and part in [0,1]
    return f'ms_{phase}_{sid}_{part}'


def source(model,task,part):
    assert part in ('train','old','new')
    return BASE/f'{model}_{task}_{part}.npz'


def taskdata(sid,part,prep=None):
    model=STREAMS[sid][1];task=STREAMS[sid][0]
    if prep is None:prep=load(PREP)
    path=source(model,task,part)
    d=restore(path,prep['files'][path.name])
    assert d['x'].shape==(len(d['key']),WIDTH)
    assert d['length'].max()<=WIDTH and d['length'].min()>0
    assert len(d['letters'])==len(LABELS[task])
    if part!='train':assert len(d['key'])==[N,NEWN][int(part=='new')]
    return d


def generator(sid,branch):
    return design.requests(np.random.default_rng([SEED,1,sid,branch]),2)


def snapshot(phase):
    return {'paid':SETUP,'validation':COMMIT}[phase]
