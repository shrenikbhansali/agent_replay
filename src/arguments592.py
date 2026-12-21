"""Infer simple household goals entirely from actions, then compare with a separate evaluator."""
import sqlite3,os,sys,re,collections,csv,functools
import locale591 as lang
import online570 as stream
from locale591 import wording,lessons,ROOT,Path,hx,sha,put,load,policy,own,src,deploy,t,field,panel
OUT=ROOT/'results/program/592'
DOC=ROOT/'notes/592_pre.md'
LOCK=OUT/'verified.json'
KINDS='put two heat cool clean light'.split()
VARS=('flag','target','destination')
def triple(d):return tuple(d[k]for k in VARS)
def recover(commands):
    # Terminal event and the effective command vocabulary supply the entire supervision.
    if not commands:return None
    held=None;transforms=collections.defaultdict(set);delivered=collections.defaultdict(set)
    for cmd in commands:
        z=cmd.split()
        if not z:continue
        if len(z)==6 and z[0]in ('take','clean','heat','cool','move') and z[2].isdigit()and z[5].isdigit():
            obj=(z[1],z[2])
            if z[0]=='take'and z[3]=='from':held=obj
            elif z[0]=='move'and z[3]=='to':
                if obj==held:held=None
                delivered[z[1],z[4]].add(z[2])
            elif z[3]=='with'and z[0]in ('clean','heat','cool'):transforms[obj].add(z[0])
    z=commands[-1].split()
    if len(z)==3 and z[0]=='use'and z[2].isdigit()and held:return ('light',held[0],z[1])
    if len(z)==6 and z[0]=='move'and z[3]=='to' and z[2].isdigit()and z[5].isdigit():
        count=len(delivered[z[1],z[4]])
        possible=transforms[z[1],z[2]]
        if len(possible)>1 or possible and count>1:return None
        kind='two' if count>1 else next(iter(possible),'put')
        return (kind,z[1],z[4])
    return None
def inverse(row):
    if not row['approved']:return None
    steps=row['steps']
    if not steps or not steps[-1]['legal']:return None
    return recover([s['cmd']for s in steps if s['legal']])
def files():
    keys=[Path(__file__),DOC,Path(stream.__file__),Path(lang.__file__),lessons.LOCK,wording.LOCK,
          t.folder('home')/'verified.json',src.folder('home','T','I')/'verified.json']
    return {str(k.resolve().relative_to(ROOT)):sha(k)for k in keys}
def enrolled():
    own.prepare()
    return wording.safe()
@functools.lru_cache(None)
def actions(channel):
    if channel in ('initial','demo'):
        return (t.read('home'),None)if channel=='initial'else(src.history('home'),None)
    assert channel in ('7U','7G','1U','1G')
    state=stream.route('olmo'+channel[0],'1','I',channel[1]);records=[];refs=[]
    for i in range(6):
        a,j,p=state[i]
        f,q,z,pin=own.unlock(a,j)
        assert pin==p
        rows=own.item(f,z,'public')['home']
        assert len(rows)==96
        refs.append(pin);records.extend(rows)
    return records,refs
def phrases(q):
    terms=re.findall('[a-z0-9]+',lessons.norm(q))
    return {''.join(terms[i:j])for i in range(len(terms))for j in range(i+1,min(i+5,len(terms))+1)}
def profile(d,v):
    q=lessons.text(d,v);exact=triple(d)
    attempt=policy.extract(lessons.PREFIX+q)
    tags=phrases(q)
    lhs,rhs=d['target']in tags,d['destination']in tags
    return dict(named=int(lhs),place=int(rhs),both=int(lhs and rhs),pred=list(triple(attempt)),match=int(triple(attempt)==exact),
                flag=int(attempt['flag']==d['flag']),target=int(attempt['target']==d['target']),
                destination=int(attempt['destination']==d['destination']))
def coverage(groups,desc):
    norm=lessons.norm
    values=list(desc.values());forms=collections.defaultdict(list)
    for d in values:
        for q in d['annotations']:forms[norm(q)].append(d)
    result={}
    for name,fn in [('template',lambda d:norm(d['template'])),('intent',triple)]:
        sel=[rows for rows in forms.values()if len(set(map(fn,rows)))>1]
        result[name]=dict(unique=len(sel),occurrences=sum(map(len,sel)),games=len({d['id']for r in sel for d in r}))
    x={}
    for label,ks in groups.items():
        rows=[desc[hx(k)]for k in ks]
        tags={str(i):[profile(d,str(i))for d in rows]for i in ('T','0','1','2')}
        assert all(g['match']for g in tags['T'])
        x[label]={k:{s:sum(y[s]for y in tab)for s in tab[0]if s!='pred'}for k,tab in tags.items()}
    return result,x
def compare(groups,desc):
    entries={}
    for v in ('T','0'):
        loc=panel.OUT/'fixed/bank1/I/--T/000' if v=='T'else lang.OUT/'fixed/rule/-T/0'
        meta=load(loc/'graded.json');assert meta['file']==sha(loc/'episodes.csv')
        steps=[r for r in csv.DictReader(open(loc/'episodes.csv'))if r['domain']=='home']
        assert [r['case']for r in steps]==list(map(hx,groups['probe']))
        data=entries[v]={}
        for r in steps:
            d=desc[r['case']]
            assert r['mission']==hx(lessons.text(d,v))and r['stamp']=='000'
            b=profile(d,v)
            data[r['case']]=dict(win=int(r['win']),steps=int(r['steps']),invalid=int(r['invalid']),match=b['match'],
                                early=int(r['at15']),empty=int(int(r['steps'])==0))
    tab={}
    for v,rows in entries.items():
        tab[v]={k:sum(r[k]for r in rows.values())for k in next(iter(rows.values()))}
        tab[v]['correct_wins']=sum(r['win']*r['match']for r in rows.values())
    flips=collections.Counter(str(entries['T'][k]['win'])+str(e['win'])for k,e in entries['0'].items())
    return tab,flips
def release(groups,desc):
    ks=set(map(hx,groups['acquire']));warm=set(map(hx,groups['warm']))
    out={};basis={};per={};errors={}
    for ch in ('initial','demo','7U','7G','1U','1G'):
        histories,refs=actions(ch)
        ref=warm if ch=='initial'else ks
        assert len(histories)==len(ref)and set(r['case']for r in histories)==ref
        predictions={r['case']:list(a)for r in histories if (a:=inverse(r))is not None}
        # Only the scoring pass consults the task. No dropping bad inferred labels.
        bad=[k for k,p in predictions.items()if tuple(p)!=triple(desc[k])]
        errors[ch]=dict(zip(VARS,[sum(p[i]!=triple(desc[k])[i]for k,p in predictions.items())for i in range(3)]))
        per[ch]=dict(n=len(histories),wins=sum(x['approved']for x in histories),inferred=len(predictions),error=len(bad),
                    declined=sum(x['approved']for x in histories)-len(predictions),distinct=len(set(map(tuple,predictions.values()))))
        out[ch]=predictions;basis[ch]=dict(refs=refs,histories=hx(histories))
        print(ch,per[ch],errors[ch],flush=True)
    return out,basis,per,errors
def verified():
    doc=load(LOCK);assert doc['files']==files()and doc['plans']==sha(OUT/'labels.json')
    return load(OUT/'labels.json'),doc
def run():
    groups,desc=enrolled();pins=files()
    drift,lex=coverage(groups,desc)
    rule,pairs=compare(groups,desc)
    print('language',drift,lex['probe'],rule,pairs,flush=True)
    learned,hist,per,errors=release(groups,desc)
    assert pins==files()
    print('verified',put(LOCK,dict(files=pins,conflict=drift,lex=lex,rule=rule,pairs=pairs,
             plans=put(OUT/'labels.json',learned),history=hist,counts=per,errors=errors,job=os.environ['SLURM_JOB_ID'])))
    assert verified()[0]==learned
if __name__=='__main__':
    os.umask(0o077);run()
