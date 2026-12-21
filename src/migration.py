"""Pinned protocol for study 74. Task definitions only, no answer keys."""
from pathlib import Path
from decimal import Decimal,InvalidOperation
import json,hashlib,gzip,sys
import re
import numpy as np
from sent import digest,stamp,load,restore,ROOT

PLAN=ROOT/'notes/74_migration_pre.md'
BASE=ROOT/'external/migration-v1'
MODELS=('olmo1','olmo7','olmo13')
PRICE=(1,7,13)
WEIGHT=sum(PRICE[1:])
TASKS=('mmlu','mmlupro','gsm','svamp')
SIZES=(14042,12032,1319,300)
SEED=740912
LIMIT=384
MC_PREFILL='The correct answer is'
MC_START='Choose the best answer to this question. Reply with only the letter of the correct option.\n\n'
MATH_START='Solve the following math word problem. Give a short solution and put the final numerical answer after #### on the last line.\n\n'
LETTERS='ABCDEFGHIJ'
CODE=('migration.py','migration_schedule.py','migration_worker.py','lmcore.py','sent.py')
CPU=('migration_stage.py','migration.py','reserve.py','quota.py','sent.py','migration_schedule.py','migration_prepare.py','migration_tokens.py')


def protocol():
    for line in PLAN.read_text().splitlines():
        items=line.split()
        if len(items)==2 and len(items[0])==64:
            assert digest(ROOT/items[1])==items[0],items


def folder(task):return BASE/TASKS[task]


def sha(z):return hashlib.sha256(np.asarray(z,dtype='<i8').tobytes()).hexdigest()


def hpred(vals):
    return hashlib.sha256(json.dumps(list(vals),ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def prompt(question,opts):
    if opts:
        assert 2<=len(opts)<=len(LETTERS)
        return MC_START+question+'\n\n'+'\n'.join(a+'. '+b for a,b in zip(LETTERS,opts))
    return MATH_START+question


def last_num(text):
    """Extract the last numeral, giving precedence to a nonempty final marker."""
    pattern=r'[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)'
    t=text.replace(',','').replace('−','-')
    primary=re.findall(pattern,t.rsplit('####',1)[-1]) if '####' in t else []
    hits=primary or re.findall(pattern,t)
    return hits[-1] if hits else '',bool(primary)


def good(pred,key):
    if not pred:return False
    try:return abs(Decimal(str(pred))-Decimal(str(key)))<=Decimal('0.000001')
    except (ValueError,InvalidOperation):return False


def order(task):
    return np.random.default_rng([SEED,task,0]).permutation(SIZES[task])


def review(task,candidates,j):
    v=np.asarray(candidates,dtype=np.int64)
    return np.random.default_rng([SEED,task,1]).choice(v,size=j,replace=False)


def schedule(task):
    inp=load(BASE/'input.json')
    assert inp['plan']==digest(PLAN)
    return restore(folder(task)/'schedule.npz',inp['tasks'][task]['schedule'])


def get_tokens(task):
    root=folder(task);info=load(root/'tokens.json')
    assert info['input']==digest(BASE/'input.json') and info['task']==task
    return restore(root/'tokens.npz',info['file']),info


def plan(stage):
    return BASE/({'screen':'launch','review':'request','verify':'commit'}[stage]+'.json')


def check_digest(path,info):
    for k,v in info['files'].items():assert digest(path/k)==v


def runfile(stage,task,side,part):
    return f'mig_{stage}_{task}_{side}_{part}'
