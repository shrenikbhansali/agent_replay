"""Inert, strict JSON protocol. Optimization opens only the selected stream and unlabeled public inputs."""
from pathlib import Path
from cl_delta import ROOT,sha,fp
from functools import lru_cache
from itertools import product
import json
FOLDER=ROOT/'results/cl/calls_feed'
SEEDS=(101,137,173,191,227,257)
STAGES=('initial','steady','shuffle','familiar','permuted','fresh','randomized')
PRIOR={'steady':'initial','shuffle':'initial','familiar':'shuffle','permuted':'shuffle','fresh':'shuffle','randomized':'shuffle'}
NEW={'fresh','randomized'}
B=20
STEPS=640
BASE=('order_beverage','book_movie_ticket','book_hotel','book_flight')
OTHER=('export_audio','set_alert','print_poster','save_document')
SUB=('primary','current','familiar','fresh')
PROOF=FOLDER/'proof.json'
def loads(path):return json.loads(path.read_text())
def compact(d):return json.dumps(d,ensure_ascii=False,separators=(',',':'))
def pick(s,k,h=None):return FOLDER/str(s)/(k+(str(h)if k=='initial'else '')+'.json')
def plan(s):
    assert s in SEEDS
    return loads(PROOF)[str(s)]
def fetch(s,k,h=None):
    p=pick(s,k,h)
    assert sha(p)==plan(s)['files'][p.name]
    return loads(p)
def trial(m,s,h,k):return f'calls_{m}_{s}_{h}_{k}'
def folder(m,s,h,k):
    f,=ROOT.glob(f'runs/{trial(m,s,h,k)}_*/complete.json')
    return f.parent
def make_prompt(q,account):
    fix=compact(q['override'])
    return ('Draft one tool call as JSON with name and arguments. Use this customer’s usual settings plus any overrides.'
            '\nCustomer: '+account+'\nRequest: '+q['text']+'\nSelected '+q['key']+': '+q['item']+
            '\nOverrides: '+fix+'\nCall:')
def call(q,schema,values):
    opts=schema[q['tool']]['fields'][1:]
    assert len(values)==len(opts)
    params={q['key']:q['item'],**dict(zip(opts,values)),**q['override']}
    return dict(name=q['tool'],arguments=params)
def candidates(q,schema):
    assert not q['override']
    return [compact(call(q,schema,v))for v in product(*schema[q['tool']]['options'])]
def strict_keys(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):raise ValueError('duplicate key')
    return d
def parse(s):
    try:
        out=json.loads(s,object_pairs_hook=strict_keys)
        if not isinstance(out,dict)or set(out)!={'name','arguments'}:return None
        args=out['arguments']
        if not isinstance(args,dict)or not isinstance(out['name'],str)or not all(isinstance(x,str)for x in args.values()):return None
        return out
    except (ValueError,TypeError,RecursionError):return None
def execute(q,schema,s):
    response=parse(s)
    if response is None:return None
    actual=response['name']
    if actual!=q['tool']:return None
    args=response['arguments'];spec=schema[actual]
    if set(args)!=set(spec['fields'])or args.get(q['key'])!=q['item']:return None
    if not all(args[k]in options for k,options in zip(spec['fields'][1:],spec['options'])):return None
    return response
