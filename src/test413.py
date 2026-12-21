"""Check context, model and generation limits for scaling, with no reference access."""
from scale413 import SIZE,ROOT,read,sha,records,tasks,tokenize,files,settings,WAYS
from schoollm import stepsizes
from panelverify import tokenizer
from sql_write import pack,batches
tok=tokenizer(SIZE);c=read(ROOT/'models'/'olmo13'/'config.json')
assert c['num_attention_heads']==c['num_key_value_heads']
assert set(WAYS)==set('DMXG')
for t in (' no',' yes'):
    assert len(tok.encode(t,add_special_tokens=False))==1
for p in files():assert p.is_file()
for ctx in 'DM':
    s=settings('train',ctx,4131)
    z=tokenize(tok,records(ctx))
    print('training',ctx,len(z),sum(len(x[1])for x in z),sum(len(x[2])for x in z),max(len(x[1])+len(x[2])for x in z))
    assert len(z)==2271
    if ctx=='D':orig=[(u,y)for u,q,y in z]
    assert [(u,y)for u,q,y in z]==orig
for g in WAYS:
    cfg=tasks(g);rows=pack(cfg,tok,4096-160)
    n=len(list(batches(rows,64,32768,160)))
    print('decoding',g,len(rows),n,max(len(x[1])for x in rows))
    assert n<100 and len(rows)==2680
print('ready',sha(ROOT/'src'/'scale413.py'))

