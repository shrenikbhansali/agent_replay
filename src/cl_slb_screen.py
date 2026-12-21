"""No feedback, scores, write actions or test cases. Inspect unlabelled serving tickets only."""
from cl_slb_env import *
from collections import Counter
import re,time
PREFIX=re.compile(r'^Current timestamp: (\d+)\n\nCustomer: (\S+) (\S+) \(zip (\d+)\) writes:\n"(.*)"$',re.S)
def screen(tier):
    start=time.monotonic()
    b=make(tier);tickets=list(b['serving'])
    env=engine(b)
    core=dict(commit=COMMIT,serving=validate(tier,tickets),n=len(tickets),tools=fp(env.tools_info))
    counts=Counter();prefix=Counter();missing=[];questions=[]
    examples=[]
    for j,t in enumerate(tickets,1):
        match=PREFIX.match(t.instruction)
        if not match:
            missing.append(t.instruction[:170])
            continue
        ts,first,last,zipcode,q=match.groups()
        assert int(ts)==j
        order_ids=re.findall(r'#W\d+',q)
        counts.update([f'order_count_{len(order_ids)}'])
        if '?'in q:counts.update(['question_mark'])
        if q.rstrip().endswith('?'):questions.append(q)
        prefix.update([re.sub(r'(#W\d+|[\d_]+)','N',q)[:19]])
        if j<=4:
            env.reset(t);ask,actions=responses(env)
            u=ask('find_user_id_by_name_zip',first_name=first,last_name=last,zip=zipcode)
            assert not u.startswith('Error')
            info=json.loads(ask('get_user_details',user_id=u))
            assert not ask('read_docs',doc='policy',section='returns').startswith('Error')
            if order_ids:
                order=json.loads(ask('get_order_details',order_id=order_ids[0]))
                prod=json.loads(ask('get_product_details',product_id=order['items'][0]['product_id']))
                examples.append([list(info),list(order),list(order['items'][0]),list(prod),list(next(iter(prod['variants'].values())))])
                assert len(actions)<=5
    summary=dict(**core,prefix=dict(prefix.most_common(48)),questions=len(questions),counts=dict(counts),
                  unmatched=len(missing),keys=examples[0]if examples else [])
    print('checked',tier,len(tickets),core['serving'],dict(counts),len(questions),len(missing),round(time.monotonic()-start,2))
    for sample in missing[:3]:print('unrecognized format',repr(sample[:60]))
    if examples:print('observable',examples[0])
    return summary
if __name__=='__main__':print('proof',put(DEST/'screen.json',{k:screen(k)for k in TAGS}))
