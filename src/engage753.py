"""Commit a rule for each upcoming game using only scores on the retained successes."""
import sqlite3,sys,os,collections,time
import answer752 as agent
from answer752 import design,ROOT,Path,hx,sha,put,load,config,STATES
from exhibit751 import VIEWS,label
OUT=ROOT/'results/program/753'
POLICIES=('D','R','copy','age','reverse','audit','global','skill','stale')
def review(mem,answers):
    # This function only sees the answers on retained questions.
    assert set(answers)=={x['key']for x in mem}
    spend=collections.Counter();net=collections.Counter()
    wins=[]
    for x in mem:
        key=x['key'];tool=label(x)
        attempts=answers[key]
        assert set(attempts)==set(VIEWS)
        hit={v:int(y['text']==x['call'])for v,y in attempts.items()}
        for y in attempts.values():
            spend['checks']+=1;spend['inputs']+=y['inputs'];spend['outputs']+=y['outputs']
        net[tool]+=hit['R']-hit['D']
        wins.append(dict(key=key,tool=tool,at=x['at'],**hit))
    assert len(net)==len({label(x)for x in mem})
    return dict(net=dict(net),delta=sum(net.values()),wins=wins,**spend)
def route(weight,top,score):
    guess=label(top)
    advantage=score['net'][guess]
    use=top['at']>weight
    age='R'if use else'D'
    return dict(D='D',R='R',copy='copy',age=age,reverse='D'if use else'R',
                audit='R'if advantage>0 else'D'if advantage<0 else age,
                skill='R'if advantage>0 else'D',**{'global':'R'if score['delta']>0 else'D'})
def decide(mem,routes,near,answers,i):
    bank={x['key']:x for x in mem}
    assert set(near)==set(routes)and set(bank)<set(routes)
    assert len(routes)-len(bank)==84*(i+1)
    assert set(answers)==set(STATES)
    result={}
    for w in STATES:
        weight=i-int(w=='before')
        check=review(mem,answers[w])
        rules={}
        for key in routes:
            if key in bank:continue
            items=[bank[k]for k in near[key]]
            assert len(items)==3
            flags=route(weight,items[0],check)
            flags['stale']=flags['audit']if w=='before'else result['before']['actions'][key]['audit']
            assert set(flags)==set(POLICIES)and all(f in ('D','R','copy')for f in flags.values())
            rules[key]=flags
        result[w]=dict(actions=rules,checks=check)
    return result
def dest(a):return OUT/a.m/a.order/a.label
def pins(a):
    sig=agent.pins(a)
    for x in map(Path,[__file__,agent.__file__]):
        sig['files'][str(x.resolve().relative_to(ROOT))]=sha(x)
    return sig
def prepare(a):
    raw,meta,stamp=agent.access(a)
    proof=load(design.path(a));out={}
    for i in range(1,6):
        _,routes,bank,mem,near,index=design.material(a.order,i)
        assert index==proof['ledger'][i-1]
        # Only training successes go to review. Policy selection gets no prediction or label on a scored game.
        ys={w:{x['key']:{v:raw[agent.slot(i,w)][routes[x['key']][v]]for v in VIEWS}for x in mem}for w in STATES}
        out[str(i)]=decide(mem,routes,near,ys,i)
    return out,stamp
def access(a):
    loc=dest(a);p=loc/'checked.json';z=load(p)
    assert z['pins']==pins(a)and z['args']==vars(a)and z['digest']==sha(loc/'rules.json')
    raw,meta,cert=agent.access(a);assert cert==z['evidence']
    return load(loc/'rules.json'),raw,sha(p)
def lock(a):
    stamp=pins(a);decisions,ref=prepare(a);job=os.environ['SLURM_JOB_ID']
    loc=dest(a);loc.mkdir(exist_ok=False,parents=True)
    assert stamp==pins(a)
    print('locked',a.m,a.order,a.label,put(loc/'checked.json',dict(job=job,args=vars(a),pins=stamp,evidence=ref,
           digest=put(loc/'rules.json',decisions))))
    assert access(a)[0]==decisions
def mock(m):
    for order in '123':
        a=config(m,order);total=0
        for i in range(1,6):
            _,routes,_,mem,near,index=design.material(order,i)
            assert index==load(design.path(a))['ledger'][i-1]
            def single(hit,x):return dict(text=x['call']if hit else'',inputs=512,outputs=9)
            ys={w:{x['key']:{v:single((v=='R')==(w=='before'),x)for v in VIEWS}for x in mem}for w in STATES}
            res=decide(mem,routes,near,ys,i)
            for w,info in res.items():
                assert info['checks']['checks']==2*len(mem)
                assert all(u['audit']==('R'if w=='before'else'D')and u['stale']=='R'for u in info['actions'].values())
                total+=len(info['actions'])
        print('mock',m,order,total,flush=True);assert total==3360
def main(mode,*args):
    if mode=='mock':return mock(*args)
    assert mode in ('verify','lock')
    if mode=='verify':
        j,*args=args;agent.run(mode,j,*args)
    lock(config(*args))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
