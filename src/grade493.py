"""Grade both frozen synthetic openings without releasing any private role fields."""
import agent_signals
from replay493 import ROOT,OUT,sha,read,write,Path,os,sys,locked,target,reset,Counter
from probe492 import facts,calls,uid,action,ast,invoke,MUTATE,state,csvfile
import re
def words(s):return re.findall(r'\w+',s.lower())
def copied(a,b,n=22):
    x,y=words(a),words(b)
    return bool(set(zip(*(x[i:]for i in range(n))))&set(zip(*(y[i:]for i in range(n)))))
def run(ids):
    assert len(ids)==len(set(ids))==2
    d=OUT
    assert not (d/'graded.json').exists()
    data={};pins={};rows=[];summary=[]
    for job in ids:
        p,a,h=locked(job);pins[job]=sha(target(job)/'seal.json');data[a.model]=h
    assert sorted(data)==['olmo13','olmo7']and list(data['olmo13'])==list(data['olmo7'])
    for i,row in enumerate(calls()):
        u=uid(i)
        if u not in data['olmo7']:continue
        db=reset();account=ast.literal_eval(row['user_id']);profile=db['users'][account]
        script=ast.literal_eval(row['instruction']);orders=set()
        for item in row['actions'].elts:
            n,k=action(item)
            if n not in MUTATE:continue
            before=state(db);invoke(db,n,k)
            if state(db)!=before and 'order_id'in k:orders.add(k['order_id'])
        for m,h in data.items():
            r=h[u];msg=' '.join(s for role,s in r['dialog']if role=='customer')
            got=r['account']==account
            ready=int(got and r['stop']=='ready')
            flags=facts(msg,profile,orders)
            rows.append(dict(uid=u,model=m,correct=int(got),incorrect=int(bool(r['account'])and not got),
               no_login=int(not r['account']),ready=ready,ready_orders=ready*flags['all_ids'],
               copy22=int(copied(msg,script)),cut=sum(int(not t['eos'])for t in r['turns']),
               inputs=r['bill']['user_input'],outputs=r['bill']['user_output'],
               messages=r['bill']['messages'],lookups=r['bill'].get('lookups',0),**flags))
    for m in data:
        sub=[r for r in rows if r['model']==m];assert len(sub)==28
        summary.append(dict(model=m,n=len(sub),**{k:sum(x[k]for x in sub)for k in sub[0]if k not in ('model','uid')}))
    csvfile(d/'cases.csv',rows);csvfile(d/'totals.csv',summary)
    print(write(d/'graded.json',dict(source=sha(Path(__file__)),inputs=pins,results={q.name:sha(q)for q in sorted(d.glob('*.csv'))})))
if __name__=='__main__':
    os.umask(0o077);run(sys.argv[1:])
