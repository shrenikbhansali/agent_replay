"""After two committed pilots, audit the information present. No text or identifiers leave this grader."""
import agent_signals
from grade489 import ROOT,sha,write,read,Path,os,locked,dest,checked,reset,state,invoke,calls,uid,action,clean,MUTATE,csvfile
import re,ast,itertools
def facts(s,user,orders):
    w=' '+' '.join(re.findall(r'\w+',s.casefold()))+' '
    def has(v):return ' '+' '.join(re.findall(r'\w+',str(v).casefold()))+' ' in w
    mail=int(user['email'].lower()in s.lower())
    who=int(has(user['name']['first_name']) and has(user['name']['last_name']))
    z=int(has(user['address']['zip']))
    used=[has(t)for t in orders]
    return dict(email=mail,both_names=who,zip=z,names_zip=who*z,identity=int(bool(mail or who*z)),
        one_id=int(any(used)),all_ids=int(bool(used)and all(used)))
def run():
    root=ROOT/'results/program/492';assert not (root/'graded.json').exists()
    rec={};pins={};rows=[]
    for j in ('7844446','7844498'):
        d=dest(j);g=read(d/'graded.json')
        pins[j]=sha(d/'graded.json')
        s,a,h=locked(j);assert len(h)==28;rec[a.model]=h
    assert len(rec)==2 and set(rec['zd'])==set(rec['olmo13'])
    for i,row in enumerate(calls()):
        u=uid(i)
        if u not in rec['zd']:continue
        account=ast.literal_eval(row['user_id']);db=reset();p=db['users'][account]
        script=ast.literal_eval(row['instruction']);orders=set();n=0;failed=0;own=1
        for expr in row['actions'].elts:
            name,kw=action(expr)
            if name not in MUTATE:continue
            sig=state(db);val=invoke(db,name,kw);delta=int(sig!=state(db))
            n+=delta;failed+=int(val.startswith('Error'))
            if delta and 'order_id'in kw:
                order=kw['order_id'];orders.add(order)
                own*=int(order in p['orders'])
        for m,h in rec.items():
            msgs=[clean(t['text'],'user')for t in h[u]['turns']if t['role']=='user']
            assert msgs
            for src,s in [('script',script),('first',msgs[0]),('all',' '.join(msgs))]:
                if src=='script'and m!='zd':continue
                rows.append(dict(sample='private'if src=='script'else m,phase=src,many_edits=int(n>1),
                 many_orders=int(len(orders)>1),at_least_one=int(n>0),failed_call=int(failed>0),
                 own_orders=own,needs_order=int(bool(orders)),**facts(s,p,orders)))
    totals=[]
    for m,phase in sorted(set((r['sample'],r['phase'])for r in rows)):
        t=[r for r in rows if (r['sample'],r['phase'])==(m,phase)]
        assert len(t)==28
        totals.append(dict(sample=m,phase=phase,n=len(t),**{k:sum(r[k]for r in t)for k in t[0]if k not in ('sample','phase')}))
    assert len(totals)==5
    root.mkdir(exist_ok=True,parents=True)
    csvfile(root/'adequacy.csv',totals)
    print(write(root/'graded.json',dict(source=sha(Path(__file__)),parents=pins,summary=sha(root/'adequacy.csv'))))
if __name__=='__main__':
    os.umask(0o077);run()
