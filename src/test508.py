"""Validate text sessions, policy-visible action effects, and terminal reward in the simulator."""
from site508 import *
from products508 import put
from shop_queries import filename
from shop_world import norm
def short(view):
    return h(json.dumps(view,sort_keys=True,ensure_ascii=False,separators=(',',':')))
def check(w,u,q,ids,long):
    trace=[];a=w.start(u)
    first=short(a)
    assert a[1]['has_search_bar']
    def step(cmd,end=False):
        nonlocal a
        x,r,d,z=w.step(cmd)
        assert isinstance(d,float)and bool(z)==end and (end or d==0)
        a=x,r
        trace.append([cmd,short(a),d,z])
        return d
    step('click[nonexistent choice 508]')
    assert short(a)==first
    submit='search['+q+']'
    step(submit)
    def ids_at(offset):
        k=ids[offset:offset+10]
        b=a[1]['clickables'];known=set(z.lower()for z in ids)
        assert [z for z in b if z in known]==[z.lower()for z in k]
    ids_at(0)
    if not ids:return dict(u=u,first=first,trace=trace,options=0,checked=False)
    if long and len(ids)>10:
        step('click[next >]');ids_at(10)
        step('click[< prev]');ids_at(0)
        step('click[back to search]');assert short(a)==first
        step(submit);ids_at(0)
    key=ids[0];open_cmd='click['+key.lower()+']'
    step(open_cmd)
    if long:
        step('click[features]');step('click[< prev]')
        step('click[< prev]');ids_at(0)
        step(open_cmd)
    chosen={};n=0;over=False
    if long:
        # Read only the public HTML button value and name on the page.
        public=w.client._parse_html().select('input[type="radio"]')
        opt=collections.defaultdict(list)
        for tag in public:opt[tag['name'].lower()].append(tag['value'])
        names=collections.defaultdict(set)
        for name,opts in opt.items():
            for v in opts:names[v].add(name)
        for group,values in opt.items():
            for v in values[:2]:
                if not v or len(names[v])>1 or v!=v.lower()or v in ('description','buy now','features','reviews','attributes','back to search','< prev','next >'):continue
                if v not in a[1]['clickables']or v.endswith('\n'):continue
                step('click['+v+']');n+=1
                if group in chosen and chosen[group]!=v:over=True
                chosen[group]=v
    y=step('click[buy now]',True)
    sess=w.server.user_sessions[str(int(u))]
    assert sess['asin']==key and sess['options']==chosen and sess['done']
    # Independent reconstruction of the selected product, choice and price, then
    # use the same source reward function in its non-verbose configuration.
    p=product(w.db,key)
    k=w.server.goals[int(u)]
    ref=w.api.get_reward(p,k,p['price'],options=chosen)
    assert abs(float(y)-float(ref))<1e-10
    return dict(u=u,first=first,trace=trace,options=n,overwrite=over,checked=True)
def run():
    tic=time.time()
    evidence=read(BEFORE/'audit.json')
    tasks=read(filename('train','tasks'))
    assert evidence['metadata']['tasks']==sha(filename('train','tasks'))
    results=[];after=[]
    with tempfile.TemporaryDirectory()as loc:
        w=Site(loc,quick=False)
        print('ready',round(time.time()-tic,1))
        try:
            for u,m,q,t,ids,kept in evidence['ids']:
                if m!='specific':continue
                cmd=tasks[u]['forms'][m];assert h(cmd)==q
                r=check(w,u,cmd,ids,len(results)%3==0)
                results.append(r)
                if len(results)%8==1:
                    b=check(w,u,cmd,ids,(len(results)-1)%3==0)
                    assert b==r
                    after.append(u)
                if len(results)%32==0:print('sessions',len(results),round(time.time()-tic,1))
        finally:w.close()
    assert len(results)==len(set(r['u']for r in results))==256
    out=dict(n=len(results),repeated=len(after),steps=sum(len(r['trace'])for r in results),
             goals=sum(r['checked']for r in results),option_steps=sum(r['options']for r in results),
             overwrite=sum(r.get('overwrite',False)for r in results))
    print(out)
    print(put(HERE/'replay.json',dict(meta=out,tests=results,again=after,files=manifest(),source=sha(HERE/'products.json'),
        check=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],wall=time.time()-tic)))
if __name__=='__main__':
    os.umask(0o077);run()
