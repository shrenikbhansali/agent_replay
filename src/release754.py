"""Shared simulator readouts for the two model states under a new programmable runtime."""
import sqlite3,sys,os,collections
import engage753 as rules
import behave666 as game
import joint674 as joint
from engage753 import agent,design,config as arg,ROOT,Path,hx,sha,put,load,STATES,VIEWS
from exhibit751 import prev,fit,cur,lib
OUT=ROOT/'results/program/754'
def config(m,order,part):
    assert part in ('123','45','1','2','3','4','5','12','34','12345')
    a=arg(m,order)
    a.part=part
    return a
def pin(a):
    sig=game.pin(a)
    sig['files'].update(rules.pins(a)['files'])
    for p in map(Path,(__file__,rules.__file__,game.__file__,joint.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def dest(a):return OUT/a.m/a.order/a.part
def access(a):
    answers={};plans={};certs={}
    for v in design.POLICIES:
        b=arg(a.m,a.order,v)
        plans[v],answers[v],certs[v]=rules.access(b)
    return plans,answers,certs
def stage(order,i,plans,answers):
    msgs,maps,bank,mem,near,rec=design.material(order,i)
    users=design.entries(order,i)
    archive={x['key']:x for x in mem}
    assert set(maps)==set(archive)|{x['case']for x in users}
    slots={};trials={};key=str(i)
    def record(u,cmd):
        p=lib.decode(cmd,bank);assert p and cmd==lib.emit(p)
        job=dict(case=u,form=p);code=hx([key,u,p])
        assert slots.setdefault(code,job)==job
        return code
    for v in design.POLICIES:
        trials[v]={}
        for w in STATES:
            current=plans[v][key][w]
            texts=answers[v][agent.slot(i,w)]
            assert set(texts)==set(msgs)
            assert set(current['actions'])=={x['case']for x in users}
            group=trials[v][w]={}
            for x in users:
                u=x['case']
                codes={view:record(u,texts[maps[u][view]]['text'])for view in VIEWS}
                codes['copy']=record(u,archive[near[u][0]]['call'])
                group[u]=codes
    # Nothing about the desired procedure or arguments has been accessed here.
    return slots,trials,rec
def tests(a):
    plans,answers,refs=access(a);batches={};trials={};calls={};actors={};indices={}
    for k in a.part:
        i=int(k)
        slots,trials[k],indices[k]=stage(a.order,i,plans,answers)
        assert not set(calls)&set(slots)
        batches[k]=slots;calls.update(slots)
        demo=sum([fit.released(a.order,j)for j in range(i+1)],[])
        actors[k]=lib.remember(demo)
        assert 28<=len(actors[k])<=96 and {x['case']for x in actors[k]}<={x['case']for x in demo}
    # The game launcher requires original dataset IDs solely to reset the environment.
    qs=design.entries(a.order,max(map(int,a.part)))
    qmap={x['case']:x for x in qs}
    assert len(qs)==len(qmap) and {x['case']for x in calls.values()}==set(qmap)
    where=cur.release('keys')
    names={k:where[k]for k in qmap}
    assert all(hx(v)==k for k,v in names.items())
    keys=list(names.values())
    cert=dict(locked=refs,plans=hx(calls),route=hx(trials),memory=hx(actors),resets=hx(qs),keys=hx(keys),indices=indices)
    # Flatten this part for the existing progress counter. It only uses the innermost dict's size.
    flat={k:{v+w+t:{u:z[t]for u,z in items.items()}for v,weights in per.items()for w,items in weights.items()for t in (*VIEWS,'copy')}
          for k,per in trials.items()}
    return dict(batch=batches,calls=calls,trials=flat,actors=actors,questions=qmap,qs=qs,keys=keys,where=names),cert
def checked(a):
    loc=dest(a);q=loc/'checked.json';z=load(q);p=loc/z['origin'];seal=load(p/'sealed.json')
    assert z['seal']==sha(p/'sealed.json')and seal['job']==z['origin'] and seal['pins']==pin(a)
    assert sha(p/'paths.json')==seal['paths']and seal['args']==vars(a)
    obj,cert=tests(a)
    assert cert==seal['refs']
    paths=load(p/'paths.json')
    assert set(paths)==set(obj['calls'])and len(paths)==z['unique']
    return paths,sha(q)
def main(mode,*args):
    if mode=='count':
        a=config(*args);obj,sig=tests(a);print('jobs',{k:len(b)for k,b in obj['batch'].items()},hx(sig));return
    run=joint.view(game.run,config=config,pin=pin,dest=dest,tests=tests)
    run(mode,*args)
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
