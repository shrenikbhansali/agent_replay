"""An engineered front end for local synthetic retail work. Customer model has no tools."""
from duo489 import ROOT,DOC,READY,STOP,checked,CAP,read,write,sha,digest,token,user,clean,request,Path,os,sys,participants,load_model,generate,NS
from retail488 import reset,invoke
from collections import Counter
import re
OUT=ROOT/'results/program/493'
OPEN=('Welcome to the store. To locate your account, please reply with only your full email address. '
      'If you use a name and ZIP instead, reply with just your first name, last name and five-digit ZIP code.')
RETRY=('I could not locate the account from that message. Please repeat the email for your own account, '
       'or your first name, last name and ZIP together on one line.')
ASK=('Thank you. What would you like me to do? Please include the order number for each request, '
     'what should change, relevant items, and any preferences about payment, address or options.')
MORE=('To make sure I cover everything in this conversation, please tell me any remaining order numbers, '
      'items, requested changes, reasons and preferences. If there is nothing to add, say "nothing else".')
def params(m):
    assert m in ('olmo7','olmo13')
    return NS(model=m,seed=4931,split='pilot',group=12,tokens=23552)
def files():
    return [Path(__file__),DOC,READY,ROOT/'notes/493_pre.md']+[ROOT/'src'/(p+'.py')for p in
        ('duo489','retail488','catalog488','surface489','lmcore')]+[ROOT/'env'/(m+'.json')for m in ('olmo7','olmo13')]
def name(a):return 'intake493_'+a.model
def login(txt):
    # Parse only literal fields offered by this message. Never inspect the data store for a candidate.
    emails=list(dict.fromkeys(re.findall(r"[\w.+%-]+@[\w-]+(?:\.[\w-]+)+",txt)))
    if len(emails)>1:return 'ambiguous',None
    if len(emails)==1:return 'mail',dict(name='find_user_id_by_email',arguments=dict(email=emails[0]))
    zipcodes=list(dict.fromkeys(re.findall(r"(?<!\d)\d{5}(?!\d)",txt)))
    if len(zipcodes)>1:return 'ambiguous',None
    if not zipcodes:return 'missing',None
    before=txt.split(zipcodes[0])[0]
    before=re.sub(r'(?i)\b(my |billing |the )?(zip( code)?|postal code)\b.*$','',before,flags=re.S)
    before=re.sub(r"(?i)^.*?\b(?:my (?:full )?name is|name:|i am|i'm|this is)\s*", '',before,flags=re.S)
    before=re.sub(r"(?i)\b(?:first name|last name|surname)\b", '',before)
    words=[w for w in re.findall(r"[A-Za-z][a-zA-Z'-]*",before)if w.lower()not in
           ('and','my','is','the','hi','hey','hello','sure','of','course','here','thank','you','yes','with','name','full','zip','code','address')]
    if len(words)!=2:return 'missing',None
    return 'name',dict(name='find_user_id_by_name_zip',arguments=dict(first_name=words[0],last_name=words[1],zip=zipcodes[0]))
def start():
    return dict(dialog=[],turns=[],tools=[],phase='open',account=None,bill=Counter(),stop=None)
def lead(h):
    assert h['stop']is None
    return {'open':OPEN,'retry':RETRY,'ask':ASK,'more':MORE}[h['phase']]
def begin(h):
    msg=lead(h);h['dialog'].append(['agent',msg]);h['bill']['messages']+=1
def finish(h,e,db):
    text=clean(e['text'],'user')
    h['turns'].append(e)
    assert h['dialog'][-1][0]=='agent' and e['role']=='user'
    bill=h['bill'];bill['user_calls']+=1;bill['user_input']+=e['inp'];bill['user_output']+=len(e['ids'])
    if STOP in text:h['stop']='customer_stop';return
    h['dialog'].append(['customer',text])
    stage=h['phase']
    if stage=='ask':h['phase']='more';return
    if stage=='more':h['stop']='ready';return
    mode,c=login(text)
    if mode=='ambiguous':h['stop']='ambiguous';return
    if c is not None:
        if h['tools']and h['tools'][0]['call']==c:h['stop']='unresolved';return
        value=invoke(db,c['name'],c['arguments'])
        h['tools'].append(dict(call=c,result=value,turn=len(h['turns'])))
        bill['lookups']+=1
        if not value.startswith(('Error','Unknown action')):
            h['account']=value;h['phase']='ask';return
    if stage=='retry':h['stop']='unresolved'
    else:h['phase']='retry'
def fixture():
    assert login('mail.example@example.invalid.')[0]=='mail'
    assert login('one@example.invalid and two@example.invalid')[0]=='ambiguous'
    assert login('Ada Test 00789')==('name',dict(name='find_user_id_by_name_zip',arguments=dict(first_name='Ada',last_name='Test',zip='00789')))
    assert login('My name is Ada Test, and my zip code is 00789.')[0]=='name'
    assert login('Test, 00789')[1]is None and login('Ada Test')[1]is None
    assert login('Ada Test 12345 or 54321')[1]is None
def run(m):
    import torch
    from lmcore import seed_all,make_run,now,meta
    os.umask(0o077)
    fixture();checked();a=params(m);seed_all(a.seed);torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    t0=now();d=make_run(name(a),a,files())
    missions=participants();keys=list(missions)
    model=load_model(a.model)
    h={k:start()for k in keys};db=reset()
    for ix in range(4):
        active=[k for k in keys if not h[k]['stop']]
        if not active:break
        for k in active:begin(h[k])
        prompts={k:request(model[0],'user',user(missions[k]),h[k]['dialog'])for k in active}
        turn=generate(model,'user',prompts,a.tokens,a.group)
        for k in active:finish(h[k],turn[k],db)
        print('interaction',ix+1,len(active),round(now()-t0,1),flush=True)
    assert all(h[k]['stop']for k in keys)
    z=dict(job=os.environ['SLURM_JOB_ID'],inputs=sha(DOC),roster=digest(keys),output=write(d/'turns.json',h),
            used=dict(sum((t['bill']for t in h.values()),Counter())),elapsed=now()-t0,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',z);print('locked',z)
if __name__=='__main__':
    if sys.argv[1]=='test':fixture();print('ok')
    else:run(*sys.argv[1:])
