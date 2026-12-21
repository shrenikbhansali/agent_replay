"""Check that staged pairing, room weights, deduplication and fee calculations recover known effects."""
import sqlite3,sys,os,itertools,collections
import assess756 as stat
from assess756 import grade,test,design,agent,rules,STATES,VARS,MEASURES,Path,hx,np
def simulator():
    order='1'
    plans={v:{}for v in VARS};answers={v:{}for v in VARS}
    for i in range(1,6):
        msgs,maps,bank,mem,near,index=design.material(order,i)
        reqs={x['case']for x in design.entries(order,i)}
        choices={w:dict(actions={u:dict()for u in reqs})for w in STATES}
        for v in VARS:
            plans[v][str(i)]=choices
            for w in STATES:answers[v][agent.slot(i,w)]={m:dict(text=mem[0]['call'])for m in msgs}
        entries,trials,proof=test.stage(order,i,plans,answers)
        assert proof==index and len(reqs)<=len(entries)<=2*len(reqs)
        assert len({x['case']for x in entries.values()})==len(reqs)
        assert all(trials[v][w]==trials['VX']['before']for v,w in itertools.product(VARS,STATES))
        print('plans',i,len(reqs),len(entries),flush=True)
    a=test.config('olmo7','1','123')
    assert grade.pins(a)==grade.pins(a)
def check():
    records={};charges={}
    for v,w in itertools.product(VARS,STATES):
        after=w=='after'
        rows=records[v,w]=[]
        for s in '123':
            for i in range(2,7):
                charges[v,w,s,i]=dict(n=i*84,check_in=i*84*30,check_out=i*84*2)
                for j in range(84*i):
                    incoming=j>=84*(i-1)
                    r=dict(order=s,release=i,case=str(j),room=j%55,goal=str(j),arrived=1+j//84,incoming=int(incoming),
                       taught=j%3==1,stored=0,verbatim=0,neighbor=1,top=int(j<84),copy_path=str(j))
                    for z in rules.POLICIES:
                        choose=z=='R'or z=='stale'and incoming or z=='audit'and not after and incoming
                        r['p_'+z]='R'if choose else('copy'if z=='copy'else'D')
                    for u in ('D','R','copy'):
                        for f in MEASURES:r[u+'_'+f]=0
                        r[u+'_inputs']=100+50*(u=='R')if u!='copy'else 0
                        r[u+'_win']=int(u=='R'or(u=='D'and(not incoming or after)))
                        r[u+'_read']=int(u=='R')
                        r[u+'_calls']=int(u!='copy')
                    rows.append(r)
    result=stat.estimate('mock','123',records,charges)
    def record(name,**items):
        y,=[x for x in result[name]if x['variant']=='VX'and all(x[k]==v for k,v in items.items())];return y
    p=np.mean(1/np.arange(2,7))
    for band,expected in zip(['all','incoming','earlier','incoming-earlier'],[p,1,0,1],strict=True):
        z=record('effects',group=band,measure='substitution')
        assert abs(z['value']-expected)<1e-8
        if band!='all':assert np.allclose([z['lo'],z['hi']],expected)
    z=record('means',group='all',policy='audit',state='before')
    assert abs(z['tokens']-(132+50*p))<1e-7 and np.isclose(z['win'],1)
    assert np.isclose(record('means',group='all',policy='audit',state='after')['switch'],p)
    assert np.isclose(record('means',group='all',policy='stale',state='after')['switch'],0)
    assert record('transitions',group='all',before='R',after='both')['count']==3*5*84
    print('test',len(rows),p,z['tokens'],flush=True)
if __name__=='__main__':simulator();check()
