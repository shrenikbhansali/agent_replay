"""Descriptive information in inventory tokens on the actual teaching presentations."""
import sqlite3,math,itertools,sys,os,csv,collections
import train664 as home
import call690 as sg
import invoke711 as st
import curr727 as twin
from curr727 import ROOT,Path,hx,put,load,sha
from catalogue699 import write
OUT=ROOT/'results/program/732'
DOC=ROOT/'notes/732_pre.md'
def entropy(seq):
    counts=collections.Counter(seq);n=sum(counts.values())
    return math.fsum(-x/n*math.log2(x/n)for x in counts.values())
def metric(rows):
    def xs(sel):return [tuple(z[k]for k in sel)for z in rows]
    def h(sel):return entropy(xs(sel))
    def acc(sel):
        grouped=collections.defaultdict(collections.Counter)
        for k,z in zip(xs(sel),rows):grouped[k][z['y']]+=1
        return sum(max(x.values())for x in grouped.values())/len(rows)
    def info(x,y,z):return (h(x+z)-h(z))-(h(x+y+z)-h(y+z))
    conditional=info('y','v','t')
    stage=h('st')-h('t');overlap=h('syt')-h('yt')
    total=info('y','v','')
    assert conditional>-1e-9 and total>-1e-9 and overlap>-1e-9
    return dict(n=len(rows),classes=len(set(xs('y'))),views=len(set(xs('v'))),H_y=h('y'),
          I_y_v=total,I_y_v_t=conditional,H_s_t=stage,H_s_yt=overlap,H_y_t=h('yt')-h('t'),H_y_vt=h('yvt')-h('vt'),
          majority=acc(''),menu=acc('v'),update=acc('t'),both=acc('vt'))
def games(o,v):
    p=ROOT/'results/program/675/all/practice.csv'
    with p.open()as f:
        rows=[q for q in csv.DictReader(f)if q['order']==o and q['model']=='7'and q['variant']=='V'+v]
    a=home.config('olmo7',o,'V'+v)
    labels=set()
    assert len(rows)==6
    for i,x in enumerate(sorted(rows,key=lambda q:int(q['stage']))):
        selected,n=home.allocation(a,i)
        assert home.hx([e['key']for e,_ in selected])==x['sequence']
        assert len(selected)==int(x['slots'])and n==int(x['old'])
        menu=sorted(home.state(o,i)[0]);labels.add(hx(menu))
        assert len(labels)==i+1
        for q,_ in selected*2:
            at=q['at']
            shown=sorted(home.state(o,at)[0])if v=='A'else menu
            name=q['call'].split(' | ')[0]
            assert name in shown
            yield dict(t=i,s=at,v=hx(shown),y=hx(name),x=q['key'])
def tools(ds,o,v):
    tr=sg if ds=='sgd'else st
    r=tr.src;a=tr.config('olmo7',o,v)
    _,bill,receipt=tr.access(a)
    def state(j):return r.state(o,j)if ds=='sgd'else r.state(j)
    regs=set()
    for i,charge in enumerate(bill['bills']):
        stats=charge['train']
        cur=state(i)[0];regs.add(hx(cur));assert len(regs)==i+1
        selected=r.choose(a,i)[0]if ds=='sgd'else r.choose(a,i)
        assert len(selected)==stats['slots']
        schedule=[]
        for rep in range(a.passes):
            tag=lambda j:r.hx([r.SEED,'schedule',rep,i,j]if ds=='sgd'else [r.SEED,'opt',i,rep,j])
            keys=[selected[j]['key']for j in sorted(range(len(selected)),key=tag)]
            schedule.extend(keys[z:z+a.batch]for z in range(0,len(keys),a.batch))
        assert r.hx(schedule)==stats['schedule']
        for q in selected*a.passes:
            at=q['at']
            shown=state(at)[0]if a.style=='A'else []if a.style=='N'else cur
            name=q['method']if ds=='sgd'else q['action']
            yield dict(t=i,s=at,v=hx(shown),y=hx(name),x=q['key'])
def pairs(v):
    fees=load(twin.loc('olmo7'))['bills'][v]
    for i,z in enumerate(fees):
        seq=twin.dispatch(i,v)
        assert hx([[k for k,b in g]for g in seq])==z['order']
        assert hx([[b for k,b in g]for g in seq])==z['mask']
        roster,history,_,_=twin.old.state(i)
        by={x['key']:x for x in history}
        for g in seq:
            for k,b in g:
                x=by[k]
                yield dict(t=i,s=x['at'],v=hx(roster if b else []),y=hx(x['action']),x=k)
def main():
    hist=[];stages=[];summaries=[];j=os.environ['SLURM_JOB_ID']
    for ds,orders,variants in [('alf','123',('A','M')),('sgd','12345',('A','M','N','A2','M2','AF','MF')),('ste','0',('A','M','N','AE','ME','NE')),('pair','0',twin.CELLS)]:
        for o in orders:
            check={}
            for v in variants:
                allrows=list(pairs(v)if ds=='pair'else games(o,v)if ds=='alf'else tools(ds,o,v))
                q=dict(source=ds,order=o,arm=v)
                signature=hx([(r['t'],r['s'],r['y'],r['x'])for r in allrows])
                track='pairs'if ds=='pair'else v[1:]
                assert check.setdefault(track,signature)==signature
                hist.append(dict(**q,without=signature,with_view=hx(allrows)))
                for part,rows in [('all',allrows),('rehearsal',[x for x in allrows if x['s']<x['t']])]:
                    z=metric(rows)
                    assert all(r['s']<=r['t']for r in rows)
                    if ds!='pair':
                        if v.startswith('A'):
                            assert abs(z['I_y_v_t']-(z['H_s_t']-z['H_s_yt']))<1e-9
                            if ds in ('ste','alf'):assert abs(z['H_s_yt'])<1e-9
                            if ds=='alf':assert z['menu']==1
                        else:assert abs(z['I_y_v_t'])<1e-9
                    if ds=='pair'and v in ('B','F','Z'):assert abs(z['I_y_v_t'])<1e-9
                    summaries.append(dict(**q,part=part,**z))
                for at,r in itertools.groupby(allrows,key=lambda r:r['t']):
                    stages.append(dict(**q,stage=at,**metric(list(r))))
            print('checked',ds,o,len(variants),flush=True)
    tables={'summary':summaries,'stages':stages,'identities':hist}
    OUT.mkdir(exist_ok=False,parents=True)
    z={k:write(OUT/(k+'.csv'),v)for k,v in tables.items()}
    pins=[DOC,Path(__file__),Path(home.__file__),Path(sg.__file__),Path(st.__file__),Path(twin.__file__),
          Path(sg.src.__file__),Path(st.src.__file__),ROOT/'results/program/675/all/practice.csv',twin.loc('olmo7')]
    print('verified',put(OUT/'checked.json',dict(job=j,tables=z,pins={str(p.relative_to(ROOT)):sha(p)for p in pins})))
if __name__=='__main__':os.umask(0o077);main()
