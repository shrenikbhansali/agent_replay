"""Exercise policy branches on mock records without seeing any task requests."""
from interface494 import *
from retail488 import reset,invoke,state,checked
from surface489 import token,ids
def letters(tr):
    for sep in ('',' '):
        q=[tr.encode(sep+x,add_special_tokens=False)for x in LETTERS]
        if all(len(x)==1 for x in q)and len(set(x[0]for x in q))==len(q):
            a=[x[0]for x in q];assert all(tr.decode([t]).strip()==s for t,s in zip(a,LETTERS));return a
    raise ValueError('no compatible labels')
def test():
    checked()
    assert affirmative('Yes, proceed.')and not any(affirmative(s)for s in ['No','Yes, but wait','maybe','yes?','Yes, actually no','###STOP###'])
    assert order_ids('first #W0012345 and w1234567 then W0012345')==['#W0012345','#W1234567']
    addr=dict(address1='04 New St',address2='',city='New City',state='WA',country='US',zip='98001')
    assert grounded(addr,'04 New St, New City, WA, US 98001')and not grounded(addr,'Use 98001')
    init=reset()
    def sim(status,label,reply,miss=False):
        o=next(x for x in init['orders'].values()if x['status']==status)
        owner=o['user_id'];key=o['order_id']
        prefix=dict(bill=dict(messages=3,lookups=1),account=owner,tools=[dict(result=owner,turn=1)],
          stop='ready',dialog=[['customer','identity'],['customer','change my order '+('#W0000000'if miss else key)],['customer','nothing more']])
        db=reset();it=propose(prefix);response=None;count=0;promptset=[]
        while True:
            try:q=it.send(response)
            except StopIteration as halt:return halt.value,count,promptset
            t=q['type']
            if t in ('read','write'):
                c=q['call'];n=c['name'];args=c['arguments']
                if t=='write':assert affirmative(reply)and n in MUTATE;count+=1
                else:assert n not in MUTATE
                response=invoke(db,n,args)
            elif t=='choice':
                promptset.append(prompt(q))
                response=label if q['kind']=='operation'else 0
            elif t=='address':response='{}'
            else:assert t=='confirm';response=reply
    texts=[]
    for status,n in [('pending',9),('delivered',3)]:
        for i in range(n):
            z,count,p=sim(status,i,'No');texts.extend(p)
            assert count==0 and not z['applied'] and z['traffic']<=18
            z,count,p=sim(status,i,'Yes')
            if status=='pending'and i==1:assert count==1 and z['exit']=='submitted'
            assert count==len(z['applied'])and z['traffic']<=18
            print('branch',status,i,count,z['exit'],flush=True)
    assert sim('pending',1,'Yes',True)[1]==0
    for key in ('olmo13','zd','olmo7'):
        tr=token(key);seq=letters(tr)
        print('vocab',key,seq,'max input',max(len(ids(tr,p))for p in texts),flush=True)
if __name__=='__main__':test()
