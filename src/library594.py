"""Mine executable verb sequences from accepted text-game interactions. No semantic labels."""
import sqlite3,collections,functools,re,sys,os,math,contextlib
from types import SimpleNamespace as NS
import arguments592 as audit
from arguments592 import lang,wording,lessons,ROOT,Path,hx,sha,put,load,policy,own,src,deploy,t,field,panel
OUT=ROOT/'results/program/594'
DOC=ROOT/'notes/594_pre.md'
LOCK=OUT/'verified.json'
MINIMUM=3
def pins():
    files=[DOC,Path(__file__),audit.LOCK,policy.PUBLIC,Path(policy.__file__),Path(audit.__file__),Path(lang.__file__),Path(wording.__file__)]
    return dict(files={str(k.resolve().relative_to(ROOT)):sha(k)for k in files},data=audit.files(),native=wording.pins())
def vocabulary():
    return policy.objects()
def phrase(tokens):
    assert len(tokens)==2 and tokens[0].isalpha()and tokens[1].isdigit()
    return ' '.join(tokens)
def abstract(commands):
    # Accept a trace only if every object binding can be checked from the actions.
    # The two replaceable positions are inferred from the first grab and last interaction.
    if not commands:return None
    effects=[s.split()for s in commands if s.split()and s.split()[0]not in ('go','examine','open','close','inventory','look')]
    if len(effects)<2 or effects[0][0]!='take'or effects[-1][0]not in ('use','move'):return None
    if len(effects[0])!=6 or len(effects[-1])!=(3 if effects[-1][0]=='use'else 6):return None
    a=effects[0][1];b=effects[-1][-2]
    held=None;taken=set();ops=[]
    for z in effects:
        verb=z[0]
        if not(len(z)==6 and z[2].isdigit()and z[5].isdigit()or len(z)==3 and z[2].isdigit()and verb=='use'):return None
        obj=phrase(z[1:3])
        if verb=='take':
            if len(z)!=6 or z[3]!='from'or held or obj in taken or z[1]!=a:return None
            taken.add(obj);held=obj
            ops.append(['take'])
        elif verb=='move':
            if len(z)!=6 or z[3]!='to'or obj!=held or z[4]!=b:return None
            ops.append(['move']);held=None
        elif verb=='use':
            if len(z)!=3 or z[1]!=b or not held:return None
            ops.append(['use'])
        elif verb in ('heat','cool','clean'):
            if len(z)!=6 or z[3]!='with'or obj!=held:return None
            ops.append([verb,z[4]])
        else:return None
    if a==b or len(ops)>12 or not a.isalpha()or not b.isalpha():return None
    return dict(code=' '.join(k[0]for k in ops),obj=a,place=b,steps=ops)
def infer(row):
    if not row['approved']or not row['steps']or not row['steps'][-1]['legal']:return None
    return abstract([s['cmd']for s in row['steps']if s['legal']])
def learn(rows,minimum=MINIMUM):
    stash=collections.defaultdict(lambda:collections.defaultdict(set));rec={}
    assert len({r['case']for r in rows})==len(rows)
    for row in rows:
        p=infer(row)
        if p:
            k=hx(p['steps']);stash[p['code']][k].add(row['case']);rec[k]=p['steps']
    bank={}
    for s,opt in sorted(stash.items()):
        k=min(opt,key=lambda u:(-len(opt[u]),u))
        if len(opt[k])>=minimum:
            bank[s]=dict(steps=rec[k],n=len(opt[k]),ways=len(opt),cases=hx(sorted(opt[k])))
    return bank
def emit(p):
    return p['code']+' | '+p['obj']+' | '+p['place']
def decode(p,bank):
    s=(p.strip().splitlines()or[''])[0].lower().strip().strip('".')
    z=[' '.join(a.split())for a in s.split('|')]
    if len(z)!=3 or z[0]not in bank:return None
    code,obj,dest=z
    obj=obj.replace(' ','');dest=dest.replace(' ','')
    if not all(v.isalpha()and v in vocabulary() for v in (obj,dest)):return None
    return dict(code=code,obj=obj,place=dest,steps=bank[code]['steps'])
def bind(row,bank):
    p=infer(row)
    if p and p['code']in bank and bank[p['code']]['steps']==p['steps']:
        q=decode(emit(p),bank)
        return p if q==p else None
    return None
def collect(row):
    assert row['approved']
    current=None;seen=collections.defaultdict(list)
    for z in row['steps']:
        if not z['legal']:continue
        cmd=z['cmd'];w=cmd.split()
        if w[:2]==['go','to']and len(w)==4:current=w[2]
        if w[0]=='take'and len(w)==6 and w[3]=='from':seen[w[1]].append(w[4])
        if w[0]=='use'and current and len(w)==3:seen[w[1]].append(current)
    return dict(seen)
def remember(rows,cap=96):
    return [dict(case=row['case'],evidence=collect(row))for row in rows if row['approved']][-cap:]
class Locator:
    def __init__(self,mode,mem):
        self.mode=mode;self.cap=len(mem)
        self.counts=collections.Counter()
        for item in mem:
            for obj,place in item['evidence'].items():
                self.counts.update((obj,p)for p in set(place))
    def pick(self,event):
        if self.mode in ('hand','hash'):
            return policy.choose('human'if self.mode=='hand'else 'hash',event)
        assert self.mode=='memory'
        obj=event['item']
        sizes=collections.Counter(policy.noun(k)for k in event['options'])
        def weight(entry):
            place=policy.noun(entry)
            return (-self.counts[obj,place]/sizes[place],hx(['519',event['goal'],obj,entry]))
        return min(event['options'],key=weight)
class Runner(policy.Procedure):
    """Typed primitive interpreter with the 519 movement and object inspection routines."""
    def __init__(self,obs,form):
        self.form=form
        self.current=None;self.checked={};self.taken=set();self.moves=[];self.messages=[]
        self.first=None;self.phase=None
        self.info=dict(places=policy.visible(obs.partition(lessons.PREFIX)[0]),goal=policy.mission(obs))
        self.it=self.program()
    def apply(self,command):
        out=yield from self.step(command)
        if out.startswith('Nothing happens.'):raise policy.Stop(self.phase+' failure')
    def program(self):
        held=None
        try:
            form=self.form
            if not form or not self.info['places']:raise policy.Stop('parse failure')
            for inst in form['steps']:
                verb=inst[0]
                if verb=='take':
                    assert held is None
                    pos,held=yield from self.find(form['obj'])
                    self.phase='take'
                    yield from self.apply('take '+held+' from '+pos)
                    self.taken.add(held)
                elif verb=='move':
                    assert held
                    self.phase='move'
                    pos=self.first_place(form['place'])
                    yield from self.go(pos,True)
                    yield from self.apply('move '+held+' to '+pos)
                    held=None
                elif verb=='use':
                    assert held
                    _,lamp=yield from self.find(form['place'])
                    self.phase='use'
                    yield from self.apply('use '+lamp)
                else:
                    assert held and verb in ('clean','heat','cool')and len(inst)==2
                    self.phase=verb
                    pos=self.first_place(inst[1])
                    yield from self.go(pos,False)
                    yield from self.apply(verb+' '+held+' with '+pos)
            raise policy.Stop('unfinished')
        except policy.Stop as e:yield dict(kind='done',reason=str(e))
def execute(session,keys,init,forms,locator,limit=50):
    # Executing a call remains subject to the same literal command limit as primitive interaction.
    assert 0<limit<=50 and len(forms)==len(keys)==len(init)
    state={i:x for i,(q,x)in enumerate(init)}
    agents=[Runner(x['obs'],p)for (q,x),p in zip(init,forms)]
    live={i:v.next()for i,v in enumerate(agents)}
    stops={};history=[[]for k in keys]
    for u in range(limit):
        moves={}
        for i,y in live.items():
            if y['kind']=='done':stops[i]=y['reason'];continue
            if y['kind']=='loc':
                pick=locator.pick(y);assert pick in y['options']
                y=agents[i].next(pick)
            assert y['kind']=='cmd'
            moves[i]=y['cmd']
        if not moves:break
        results=session.step(state,moves);live={}
        assert set(results)==set(moves)
        for i,cmd in moves.items():
            x=state[i];y=results[i]
            history[i].append(dict(before=hx(x),cmd=cmd,legal=int(cmd in x['menu']),after=hx(y)))
            state[i]=y
            if y['end']:stops[i]='solved'
            else:live[i]=agents[i].next(y['obs'])
    out=[]
    for i,k in enumerate(keys):
        y=state[i];p=history[i];n=len(p)
        assert n==limit or i in stops
        assert int(y['score'])==int(y['end'])and len(agents[i].moves)>=n
        out.append(dict(case=hx(k),first=hx(init[i][1]),mission=hx(init[i][0]),path=p,steps=n,
                        win=int(y['end']),reason=stops.get(i,'limit'),invalid=sum(1-v['legal']for v in p)))
    return out
# These diagnostic labels are used only to score or to run the oracle check.
def label(p):
    k=p['code'];seq=k.split()
    return ['light'if seq[-1]=='use'else 'two'if seq.count('take')>1 else
            next((v for v in seq if v in ('heat','cool','clean')),'put'),p['obj'],p['place']]
def oracle(rec,bank):
    good=[code for code in bank if label(dict(code=code,obj='a',place='b'))[0]==rec['flag']]
    if len(good)!=1:return None
    return decode(emit(dict(code=good[0],obj=rec['target'],place=rec['destination'])),bank)
def scan(rows,bank,desc):
    choices={r['case']:p for r in rows if(p:=bind(r,bank))}
    failures=[k for k,p in choices.items()if tuple(label(p))!=audit.triple(desc[k])]
    return dict(n=len(rows),wins=sum(r['approved']for r in rows),inferred=sum(infer(r)is not None for r in rows),
                available=len(choices),errors=len(failures),key=hx(choices))
def fixed():
    groups,desc=audit.enrolled()
    _,a=audit.verified()
    reports={};initial=None
    for ch in ('initial','demo','7U','7G','1U','1G'):
        histories,refs=audit.actions(ch)
        assert dict(refs=refs,histories=hx(histories))==a['history'][ch]
        lib=learn(histories)
        if ch=='initial':initial=lib
        reports[ch]=dict(self=scan(histories,lib,desc),warm=scan(histories,initial,desc),bank=lib)
        print('bank',ch,len(lib),reports[ch]['self'],flush=True)
    return reports
def verified():
    doc=load(LOCK)
    assert doc['pins']==pins()
    return doc['audit']['initial']['bank']
def run():
    sig=pins()
    facts=fixed()
    assert pins()==sig
    print('sealed',put(LOCK,dict(pins=sig,job=os.environ['SLURM_JOB_ID'],audit=facts)))
    assert verified()==facts['initial']['bank']
if __name__=='__main__':
    os.umask(0o077);run()
