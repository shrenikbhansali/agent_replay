"""Common definitions for note 55. No code from dataset repositories."""
from stats_io import *
import string

SETS=('dbpedia','news')
TRAIN=(560000,120000)
TEST=(70000,7600)
START=(0,14)
STOP=(14,18)
LABELS=('company','educational institution','artist','athlete','office holder','means of transportation',
        'building','natural place','village','animal','plant','album','film','written work',
        'world news','sports news','business news','science or technology news')
ANSWERS=tuple(' '+c for c in string.ascii_uppercase[:len(LABELS)])
PREFIX='Classify the text using exactly one letter from this list.\n'+'\n'.join(
    a.strip()+'. '+label for a,label in zip(ANSWERS,LABELS))+'\nText: '
SUFFIX='\nAnswer:'
DEST=ROOT/'external/increment-v1'
MODELS=('olmo1','olmo7')
CASES=tuple((task,model,seed) for model in MODELS for seed in ((11,23,47) if model=='olmo1' else (11,)) for task in range(2))
BRANCHES=('sequential','rehearsal')
SNAPS=('old',*BRANCHES)
PHASES=('first','review','validation')
SEEDS=(11,23,47)


def name(task,model,seed):return f'{SETS[task]}_{model}_{seed}'


def planseed(sid,stage):
    assert stage in ('side','folds','audit','replay')
    return 4540123+591*sid+{'side':0,'folds':139,'audit':227,'replay':189}[stage]


def arrays(file,check=None):
    if check is not None:assert digest(file)==check
    with np.load(file,allow_pickle=False) as z:return dict(z)


def freeze(file,meta):
    with file.open('x') as f:json.dump(meta,f,sort_keys=True,indent=2,allow_nan=False)
    return digest(file)


def base_files(model):
    return DEST/f'tokens_{model}.npz',DEST/f'encoding_{model}.json'


def directory(sid):return DEST/name(*CASES[sid])


def link(sid,phase):
    return directory(sid)/{'first':'assignment.json','review':'request.json','validation':'committed.json'}[phase]


def fmt(tab):
    return {k:str(v) if isinstance(v,Path) else v.item() if isinstance(v,np.generic) else v for k,v in tab.items()}


def stats(tab):return dict(n=len(tab),tokens=int(tab.sum()),max=int(tab.max()),mean=float(tab.mean()))
