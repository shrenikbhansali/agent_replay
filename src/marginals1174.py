"""Maximize alignment with the expert under exact exposure margins."""
import os,sys,json,subprocess,collections,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/program/1174'
PLAN=ROOT/'notes/1174_pre.md'
PY='/usr/local/pace-apps/manual/packages/anaconda3/2023.03/bin/python3'
LEVELS=('batch','exact','slotverb','verb','plain')
def hit(v):return int(v['matches']['memory'])
def margins(v,level):
    verb=v['cmd'].split(' ')[0]
    keys=[('game',v['game']),('line',v['line']),('slot',v['slot'])]
    if level in ('exact','batch'):keys.append(('cmd',v['cmd']))
    if level=='batch':keys.append(('step',v['step']))
    if level=='slotverb':keys.append(('verbslot',verb,v['slot']))
    if level=='verb':keys.append(('verb',verb))
    return keys
def organize(rr):
    order=list(range(len(rr)));random.Random(115401).shuffle(order)
    for j,i in enumerate(order):rr[i]['step']=j//8
    groups=collections.defaultdict(list)
    for v in rr:groups[(v['game'],v['index'])].append(v)
    return list(groups.values())
def optimize(blocks,level):
    import numpy as np
    import scipy,scipy.sparse as sp
    from scipy.optimize import milp,Bounds,LinearConstraint
    n=len(blocks);groups={};ii=[];jj=[];objective=[]
    for j,block in enumerate(blocks):
        for v in block:
            for k in margins(v,level):
                ii.append(groups.setdefault(k,len(groups)));jj.append(j)
        objective.append(sum(map(hit,block)))
    size=np.array(list(map(len,blocks)))
    mat=sp.csc_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(groups),n))
    eq=sp.hstack([mat,-mat]);lim=sp.hstack([sp.eye(n)]*2)
    c=np.r_[-np.array(objective),objective]+.0001*np.r_[size,size]
    opt=milp(c,integrality=1,bounds=Bounds(0,1),constraints=[LinearConstraint(eq,0,0),LinearConstraint(lim,0,1)],
             options={'time_limit':90.,'mip_rel_gap':0.})
    assert opt.x is not None and np.max(abs(np.rint(opt.x)-opt.x))<1e-4
    change=np.rint(opt.x[:n]-opt.x[n:]).astype(int)
    assert np.all(mat@change==0)and np.max(abs(change))<=1
    return dict(level=level,delta=change.tolist(),margins=len(groups),scipy=scipy.__version__,
        status=int(opt.status),message=opt.message,optimal=bool(opt.success),bound=round(float(-opt.mip_dual_bound),6),
        objective=round(float(-opt.fun),6))
def check(rr,plans,level):
    sets=[collections.Counter()for i in range(2)]
    arm=collections.Counter()
    repeats=collections.defaultdict(set)
    slots=collections.Counter();cm=collections.Counter()
    for v in rr:
        x,y=plans[v['key']]
        assert type(x)==type(y)==bool
        for side,flag in enumerate((x,y)):
            if flag:
                sets[side].update(margins(v,level))
                arm['match' if side==0 else 'control']+=hit(v)
                arm['search' if side==0 else 'control_search']+=int(v['search'])
        repeats[v['game'],v['index']].add(int(x)-int(y))
        slots[v['slot']]+=int(x)-int(y)
        cm[v['cmd']]+=int(x)-int(y)
    assert all(len(v)==1 for v in repeats.values())and sets[0]==sets[1]
    assert all(sets[0]['game',v['game']]==4 for v in rr)
    assert not any(slots.values())and len(plans)==1776
    arm['additional']=arm['match']-arm['control']
    arm['changed']=sum(x!=y for x,y in plans.values())
    arm['displayed']=sum(x for x,y in plans.values());assert arm['displayed']==888
    arm['changed_games']=len({v['game']for v in rr if len(set(plans[v['key']]))==2})
    arm['targets_unbalanced']=sum(abs(x) for x in cm.values())//2
    return dict(arm)
def build(rr,blocks,result):
    from trace499 import hx
    plans={}
    for entries,delta in zip(blocks,result['delta'],strict=True):
        for v in entries:plans[v['key']]=[delta>0,delta<0]
    for i in range(0,len(rr),8):
        group=rr[i:i+8]
        assert len({v['game']for v in group})==1
        keys=[v['key']for v in group]
        left=4-sum(plans[k][0]for k in keys)
        both=sorted((k for k in keys if not any(plans[k])),key=lambda k:hx([1174,'fill',k]))
        assert 0<=left<=len(both)
        for k in both[:left]:plans[k]=[True,True]
    stats=check(rr,plans,result['level'])
    assert abs(result['objective']-(stats['additional']-stats['changed']*.0001))<1e-5
    return plans,stats
def main():
    import sqlite3
    import pairs1173 as p
    from trace499 import hx,put,sha
    rr=list(p.examples('memory'));blocks=organize(rr)
    light=[[{k:v[k]for k in ('game','slot','line','step','cmd','matches')}for v in bb]for bb in blocks]
    job=os.environ['SLURM_JOB_ID'];root=OUT/job
    rec=dict(job=job,source=sha(Path(__file__)),plan=sha(PLAN),pins=p.pins(),results={},selected=None)
    for level in LEVELS:
        env=dict(os.environ)
        for k in ('PYTHONPATH','PYTHONHOME'):env.pop(k,None)
        out=subprocess.run([PY,'-I',__file__,'solve',level],env=env,input=json.dumps(light),
                           text=True,stdout=subprocess.PIPE,check=True)
        row=json.loads(out.stdout)
        plans,m=build(rr,blocks,row)
        print(level,m,row['message'],row['bound'],flush=True)
        put(root/(level+'.json'),plans)
        row.pop('delta')
        rec['results'][level]=dict(row,stats=m,hash=sha(root/(level+'.json')))
        if rec['selected']is None and m['additional']>=100:rec['selected']=level
    put(root/'checked.json',rec)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1]=='solve'and sys.argv[2]in LEVELS
        print(json.dumps(optimize(json.load(sys.stdin),sys.argv[2])))
    else:main()
