"""Grade only sealed calls and verified simulator paths. Keep observed reuse and costs explicit."""
import sqlite3,os,sys,collections,time
import release754 as test
from release754 import rules,agent,design,fit,prev,cur,lib,ROOT,hx,sha,put,load,Path,VIEWS,STATES
from trend564 import write,sheet
OUT=ROOT/'results/program/755'
MEASURES='win at15 routine item place joint steps invalid inputs outputs read calls copied missed falsewin'.split()
def pins(a):
    sig=test.pin(a);p=Path(__file__).resolve()
    sig['files'][str(p.relative_to(ROOT))]=sha(p)
    return sig
def dest(a):return OUT/a.m/a.order
def original(m,s):
    p=ROOT/'results/program/674'/m/s/'fixed';q=p/'checked.json'
    z=load(q);assert z['files']['cases']==sha(p/'cases.csv')
    index={}
    for r in sheet(p/'cases.csv'):
        if r['variant']not in design.POLICIES or r['status']=='repeat'or r['stage']=='1':continue
        k=r['variant'],int(r['stage'])-1,r['case'],'D'if r['tag']=='plain'else'R'
        assert k not in index;index[k]=r
    assert len(index)==len(design.POLICIES)*2*(4*84+504)
    return index,sha(q)
def charge(count,i,w,v,policy,n):
    assert n==84*(i+1)
    return dict(order=count,release=i+1,state=w,variant=v,n=n,
                checks=policy['checks'],check_in=policy['inputs'],check_out=policy['outputs'],
                correct_D=sum(r['D']for r in policy['wins']),correct_R=sum(r['R']for r in policy['wins']),
                retained=len(policy['wins']),gain=policy['delta'],procedures=len(policy['net']))
def fetch(m,s,parts):
    a=test.config(m,s,'12345')
    assert ''.join(parts)==a.part
    plans,answers,certs=test.access(a);paths={};receipts={}
    for part in parts:
        done,receipts[part]=test.checked(test.config(m,s,part))
        assert not set(done)&set(paths);paths.update(done)
    # The learner and its routing decisions are now fixed. Read goals for grading only.
    _,desc=lib.audit.enrolled()
    ref,prior=original(m,s)
    known={x['case']:j for j in range(6)for x in prev.public(s,j)[32:]}
    assert len(known)==504
    rows=[];charges=[];comparisons=[];used=set()
    norm=design.data.lessons.norm
    for i in range(1,6):
        k=str(i)
        seen,trial,index=test.stage(s,i,plans,answers)
        assert set(seen)<=set(paths)
        used.update(seen)
        _,routes,bank,mem,near,_=design.material(s,i)
        arc={z['key']:z for z in mem}
        train=[z for j in range(i+1)for z in fit.released(s,j)if lib.bind(z,bank)]
        forms={tuple(lib.label(lib.bind(z,bank)))for z in train}
        strings={norm(z[f])for z in train for f in ('q','second')}
        held={tuple(lib.label(lib.decode(z['call'],bank)))for z in mem}
        assert held<=forms
        for v in design.POLICIES:
            for w in STATES:
                policy=plans[v][k][w]
                charges.append(charge(s,i,w,v,policy['checks'],len(policy['actions'])))
                texts=answers[v][agent.slot(i,w)]
                for x in design.entries(s,i):
                    u=x['case'];y=desc[u]
                    target=lib.audit.triple(y)
                    hits=[arc[z]for z in near[u]]
                    assert u not in arc and known[u]<=i
                    expected=int(known[u]==i)
                    row=dict(order=s,release=i+1,variant=v,state=w,case=u,room=y['room'],family=y['family'],
                        arrived=known[u]+1,incoming=expected,goal=hx(target),taught=int(target in forms),
                        stored=int(target in held),verbatim=int(norm(x['q'])in strings),neighbor=hits[0]['at']+1,
                        top=int(hits[0]['at']==known[u]),**{'p_'+nm:view for nm,view in policy['actions'][u].items()})
                    assert set(policy['actions'][u])==set(rules.POLICIES)
                    for view in (*VIEWS,'copy'):
                        tag=trial[v][w][u][view];rec=paths[tag];p=seen[tag]['form'];call=lib.emit(p)
                        assert rec['case']==u and rec['mission']==hx(x['q'])
                        txt=texts[routes[u][view]]if view in VIEWS else dict(text=hits[0]['call'],inputs=0,outputs=0)
                        assert call==txt['text']and tag==hx([k,u,p])
                        op,obj,place=(int(left==right)for left,right in zip(target,lib.label(p),strict=True))
                        exact=op*obj*place
                        yes=rec['win'];n=rec['steps']
                        result=dict(win=yes,at15=int(yes and n<=15),routine=op,item=obj,place=place,joint=exact,steps=n,
                            invalid=rec['invalid'],inputs=txt['inputs'],outputs=txt['outputs'],read=int(view=='R'),
                            calls=int(view in VIEWS),copied=int(any(g['call']==call for g in hits)),missed=exact*(1-yes),falsewin=(1-exact)*yes)
                        assert set(result)==set(MEASURES)
                        row.update({view+'_'+name:val for name,val in result.items()})
                        row[view+'_path']=tag
                        if w=='after'and view in VIEWS and (expected or i==5):
                            old=ref.pop((v,i,u,view))
                            assert old['goal']==row['goal']and int(old['inputs'])==txt['inputs']
                            same=int(old['call']==call)
                            if same:
                                for name in ('steps','win','invalid','joint','outputs','at15'):
                                    assert int(old[name])==result[name],name
                            comparisons.append(dict(order=s,release=i+1,variant=v,view=view,case=u,same=same,old=int(old['win']),new=yes))
                    rows.append(row)
    assert len(rows)==10080 and len(charges)==30 and set(paths)==used and not ref
    return dict(cases=rows,costs=charges,overlap=comparisons),dict(frozen=certs,play=receipts,prior=prior)
def main(m,s,*parts):
    a=test.config(m,s,'12345');stamp=pins(a)
    docs,certs=fetch(m,s,parts)
    assert stamp==pins(a)
    loc=dest(a);loc.mkdir(exist_ok=False,parents=True)
    files={k:write(loc/(k+'.csv'),rows)for k,rows in docs.items()}
    print('comparison',sum(x['same']for x in docs['overlap']),len(docs['overlap']))
    print('checked',put(loc/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],pins=stamp,files=files,certs=certs,model=m,order=s)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
