"""Apply the hand-coded procedure to committed synthetic conversations. The solver sees read responses only."""
from replay493 import ROOT,DOC,sha,write,read,Path,os,sys,token,locked,target as intake,checked,digest,Counter,reset
from duo489 import participants,load_model,generate,request,clean,user,NS,invoke,READY
from retail488 import MUTATE,state
from surface489 import ids,CAP
from interface494 import propose,prompt,affirmative
from test494 import letters
import json,math
OUT=ROOT/'results/program/494'
def params(m,j):
    assert m in ('zd','olmo13') and j in ('7844598','7844599')
    return NS(model=m,opening=j,seed=4941,split='pilot',limit=18,group=6,tokens=16000)
def name(a):return 'clerk494_'+a.model
def files():
    return [Path(__file__),ROOT/'notes/494_pre.md',DOC,READY]+[ROOT/'src'/(n+'.py')for n in
       ('duo489','test494','interface494','intake493','replay493','surface489','retail488','catalog488','lmcore')]+[
          ROOT/'env'/(m+'.json')for m in ('olmo7','olmo13','zd')]
class Local:
    def __init__(self,pre):
        self.owner=pre['account'];self.orders=set();self.products=set()
        self.store=reset();self.authorized=False;self.closed=False
        self.approval=None;self.confirmed=0;self.applied=0
        self.bill=Counter()
        for k in ('lookups','messages','user_calls','user_input','user_output'):self.bill[k]=pre['bill'].get(k,0)
        for tool in pre['tools']:
            c=tool['call'];assert c['name']in ('find_user_id_by_email','find_user_id_by_name_zip')
            assert invoke(self.store,c['name'],c['arguments'])==tool['result']
    def do(self,q):
        t=q['type'];assert t in ('read','write')
        c=q['call'];n=c['name'];args=c['arguments']
        assert self.owner and not self.closed
        if t=='read':
            assert self.approval is None
            if n=='get_user_details':assert args==dict(user_id=self.owner)
            elif n=='get_order_details':assert args['order_id']in self.orders
            elif n=='get_product_details':assert args['product_id']in self.products
            else:raise ValueError(n)
        else:
            assert self.authorized and n in MUTATE
            if n=='modify_user_address':assert args['user_id']==self.owner
            else:assert args['order_id']in self.orders
            self.applied+=1
        self.bill[t]+=1
        s=invoke(self.store,n,args)
        if t=='read'and not s.startswith(('Error','Unknown action')):
            obj=json.loads(s)
            if n=='get_user_details':self.orders=set(obj['orders'])
            elif n=='get_order_details':
                assert obj['user_id']==self.owner
                self.products.update(v['product_id']for v in obj['items'])
        return s
    def reply(self,q,e):
        t=q['type']
        if t=='choice':
            vals=e['logits'];assert len(vals)==len(q['options'])and all(math.isfinite(v)for v in vals)
            pick=max(range(len(vals)),key=lambda i:vals[i])
            assert e['choice']==pick
            self.bill['agent_input']+=e['inp'];self.bill['agent_output']+=1
            self.bill['decisions']+=1
            return pick
        z=e['text']
        if t=='address':
            self.bill['agent_input']+=e['inp'];self.bill['agent_output']+=len(e['ids'])
            self.bill['fills']+=1;return z
        assert t=='confirm'and self.approval is None
        self.bill['user_input']+=e['inp'];self.bill['user_output']+=len(e['ids'])
        self.bill['user_calls']+=1;self.bill['messages']+=1
        self.approval=clean(z,'user');self.authorized=affirmative(self.approval)
        self.confirmed+=1
        return self.approval
    def finish(self,item):
        assert item['traffic']==sum(self.bill[k]for k in ('messages','lookups','read','write'))<=18
        assert len(item['applied'])==self.applied
        if self.applied:assert self.authorized and self.confirmed==1
        self.closed=True
        return dict(outcome=item,bill=dict(self.bill),final=state(self.store))
def customer_context(t,q,h,role):
    assert q['type']=='confirm'
    return request(t,'user',user(role),h['dialog']+[['agent',q['message']]])
def agent_context(t,q):
    assert q['type']in ('choice','address')
    x=ids(t,prompt(q));assert 0<len(x)<=4096-CAP['agent']
    return x,dict(fp=digest(x))
def decide(model,x,tag,tags):
    import torch
    t,net=model
    with torch.inference_mode():
        seq=torch.tensor([x],dtype=torch.long,device='cuda')
        hidden=net.model(input_ids=seq,use_cache=False).last_hidden_state[:,-1,:]
        chosen=tags[:len(tag['options'])]
        where=torch.tensor(chosen,dtype=torch.long,device=hidden.device)
        bank=net.get_output_embeddings()
        assert bank.bias is None
        z=torch.nn.functional.linear(hidden.float(),bank.weight.index_select(0,where).float())[0]
        vals=z.tolist()
        return dict(inp=len(x),fp=digest(x),tokens=chosen,logits=vals,choice=int(z.argmax()))
def run(m,j):
    import torch
    from lmcore import seed_all,make_run,now,meta
    os.umask(0o077);start=now();a=params(m,j)
    checked();_,c,opening=locked(j);keys=list(opening);missions=participants();assert keys==list(missions)
    seed_all(a.seed);torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    d=make_run(name(a),a,files())
    agent=load_model(a.model);customer=load_model(c.model)if c.model!=a.model else agent
    tags=letters(agent[0]);print('ready',m,c.model,round(now()-start,1),flush=True)
    cl={k:Local(opening[k])for k in keys}
    seq={k:propose(opening[k])for k in keys}
    resp=dict.fromkeys(keys,None)
    logs={k:[]for k in keys};result={};total=Counter()
    for step in range(250):
        active={};inputs={'confirm':{},'address':{}}
        for k in keys:
            if k in result:continue
            try:q=seq[k].send(resp[k])
            except StopIteration as halt:
                end=cl[k].finish(halt.value);result[k]=dict(events=logs[k],**end)
                total.update(end['bill']);continue
            t=q['type'];z=dict(q=q);logs[k].append(z)
            if t in ('read','write'):z['value']=resp[k]=cl[k].do(q)
            elif t=='choice':
                x,_=agent_context(agent[0],q)
                e=decide(agent,x,q,tags);z['e']=e;resp[k]=cl[k].reply(q,e)
            else:
                inputs[t][k]=(customer_context(customer[0],q,opening[k],missions[k])if t=='confirm'else agent_context(agent[0],q))
                active[k]=q
        for t,role,model in [('confirm','user',customer),('address','agent',agent)]:
            if not inputs[t]:continue
            e=generate(model,role,inputs[t],a.tokens,a.group)
            for k,x in e.items():
                logs[k][-1]['e']=x;resp[k]=cl[k].reply(active[k],x)
        if step%4==0:print('event',step,len(result),round(now()-start,1),flush=True)
        if len(result)==len(keys):break
    assert sorted(result)==sorted(keys)
    out={k:result[k]for k in keys}
    z=dict(job=os.environ['SLURM_JOB_ID'],inputs=sha(DOC),intake=sha(intake(j)/'seal.json'),roster=digest(keys),
            used=dict(total),output=write(d/'events.json',out),elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',z);print('done',z)
if __name__=='__main__':run(*sys.argv[1:])
