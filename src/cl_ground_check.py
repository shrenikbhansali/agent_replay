"""Verify both controlled streams and evaluation layouts. No evaluation truth is needed to prepare training."""
from cl_ground import *
from collections import Counter,defaultdict
from transformers import AutoTokenizer
import re,argparse
def parse(row):
    x,y,idx,part,mode,seq,letters,lab=row
    lines=x.splitlines()
    assert len(lines)==8 and lines[1].startswith('Request: ')and lines[2]=='Search results:'and lines[-1]=='Letter:'
    txt=[None]*4
    assert sorted(seq)==sorted(letters)==sorted(lab)==[0,1,2,3]
    for j,line in enumerate(lines[3:7]):
        assert line[:4]=='['+chr(65+letters[j])+'] ' and lab[seq[j]]==letters[j]
        txt[seq[j]]=line[4:]
    assert max(len(v.split())for v in txt)<=84 and len(lines[1][9:].split())<=112
    return [lines[1][9:],txt]
def tokens(tok,rows):
    q=[r[0]for r in rows]
    def enc(v):return tok(v,add_special_tokens=False,return_attention_mask=False,verbose=False).input_ids
    y=enc(q)
    assert len(y)==len(rows)
    labels=enc(list(LABELS));assert all(len(c)==1 for c in labels)
    for j,text in enumerate(LABELS):
        assert [z+labels[j]for z in y[:8]]==enc([x+text for x in q[:8]])
    assert max(map(len,y))<2048
    return dict(count=sum(map(len,y)),max=max(map(len,y)),min=min(map(len,y)),digest=fp(y))
def paired(data,answers,aligned,random):
    wins=Counter();assignment=defaultdict(list);slots=defaultdict(list)
    for p,q in zip(data[aligned],data[random]):
        assert p[1:5]==q[1:5]and p[7]==q[7]and p[6][0]==p[1]
        assert parse(p)==parse(q)
        j=q[2]
        y=answers[q[3]]['details'][j]['target']
        assert q[7][y]==q[1]
        assert p[5][0]==y
        assignment[j].append(p[1]);slots[j].append(q[5].index(y))
        wins[p[1],q[5].index(y)]+=1
    for k in (assignment,slots):
        for order in k.values():assert len(set(order))==4 and len(set(Counter(order).values()))==1
    assert len(wins)==16
    print('paired',aligned,min(wins.values()),max(wins.values()),flush=True)
def repeated(rows):
    states={}
    for g in range(0,len(rows),4):
        group=rows[g:g+4]
        assert len(group)==4 and len({a[2]for a in group})==1
        key=group[0][2];qs=[]
        for a in group:
            assert a[1]==-1 and a[6]==group[0][6]
            q=parse(a)
            if key in states:assert states[key]==q
            states[key]=q
            qs.append(q)
        for i in range(4):
            assert sorted(row[5][i]for row in group)==list(range(4))
            assert sorted(row[7][i]for row in group)==list(range(4))
    return states
def data(s,part,tok):
    kinds={'dolphin':2400}if part=='test'else dict(shortcut=2304,learn=2304,ordered=768,permuted=768,practice=768,held=344,blank=24)
    data={};digest={}
    for k,n in kinds.items():
        p=path(s,k);rows=get(p);assert len(rows)==n
        data[k]=rows
        digest[k]=dict(sha=sha(p),fp=fp(rows),n=n,**tokens(tok,rows))
        print(s,k,n,digest[k]['count'],digest[k]['max'],flush=True)
    arm='dolphin'if part=='test'else'held'
    freq=Counter(tuple(x[6])for x in data[arm][::4])
    assert set(freq)==set(TUPLES) and max(freq.values())-min(freq.values())<=1
    print('layout',s,arm,min(freq.values()),max(freq.values()))
    if part=='test':
        state=repeated(data['dolphin'])
        assert len(state)==600 and all(row[5]==[0,1,2,3]for row in data['dolphin'][::4])
        return digest
    truth=get(path(s,'audit'))
    assert sum(len(v['corpus'])for v in truth.values())==len({h for g in truth.values()for h in g['corpus']})==859
    assert len({r['query']for p in truth.values()for r in p['details']})==470
    for a,b in [('shortcut','learn'),('ordered','permuted')]:
        paired(data,truth,a,b)
        assert digest[a]['count']==digest[b]['count']
    assert len(repeated(data['held']))==86 and len(repeated(data['practice']))==96
    asserts=Counter(x[2]for x in data['practice'])
    assert len(asserts)==96 and set(asserts.values())=={8}
    assert all(z['target']==-1 for z in truth['practice']['details'])
    parts={};amb={}
    for k,key in [('learn','learn'),('permuted','update'),('practice','practice'),('held','test')]:
        texts={a[2]:parse(a)for a in data[k]}
        parts[key]={fp(w.casefold())for q,docs in texts.values()for w in docs}
        ambiguous=0
        for j,(q,docs)in texts.items():
            y=truth[key]['details'][j]['target']
            if y>=0 and docs.count(docs[y])>1:ambiguous+=1
        amb[key]=ambiguous
    print('clipped overlap',s,{a+'/'+b:len(v&parts[b])for a,v in parts.items()for b in parts if a<b},'ambiguous',amb)
    assert all(not(v&parts[b])for a,v in parts.items()for b in parts if a<b)
    assert not amb['learn']and not amb['update']
    return digest

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['source','test'])
    args=p.parse_args()
    assert sha(ROOT/'models/olmo1/tokenizer.json')==sha(ROOT/'models/olmo7/tokenizer.json')
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo1'),trust_remote_code=False,local_files_only=True)
    checks={str(s):data(s,args.split,tok)for s in SEEDS}
    where=DIR/('check_'+args.split+'.json')
    where.write_text(json.dumps(checks,indent=2))
    print('verified',args.split,sha(where))
    if args.split=='test' and (DIR/'check_source.json').exists():
        earlier=fetch(DIR/'check_source.json')
        combined={s:{**earlier[s],**checks[s]}for s in earlier}
        CHECK.write_text(json.dumps(combined,indent=2))
        print('verified combined',sha(CHECK))
