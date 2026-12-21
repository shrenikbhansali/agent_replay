"""Compile arithmetic-only accepted traces. AST visitors never evaluate host-language code."""
import ast,re,json,sys,collections
from fractions import Fraction
from solver_bank import program_path
from solver_data import OUT,read,sha,write,hashid
from solver_tools import numeric,calculator
from solver_chat import readout2

# A position in the task binds a quantity. Do not treat dates or fractions as single amounts.
FIGURE=re.compile(r'(?<![\d.])(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)')
SYMBOL={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}
def numbers(q):
    return [(a.start(),a.end(),a[0].replace(',',''))for a in FIGURE.finditer(q)]
def substitute(q,replacements):
    s=q
    for k,(l,r,v) in reversed(list(enumerate(numbers(q)))):
        if k in replacements:s=s[:l]+str(replacements[k])+s[r:]
    return s
def decompose(raw,q):
    original=calculator(raw)
    src=raw.strip().replace('−','-').replace('×','*').replace('÷','/')
    tick=chr(96)
    src=re.sub(r'^calc(?:ulator)?\s*:\s*','',src,flags=re.I)
    src=re.sub('^'+tick*3+r'(?:text|calc)?[ \t]*\n','',src,flags=re.I).strip(tick+' \t\n')
    locs=collections.defaultdict(list)
    for j,(_,_,v)in enumerate(numbers(q)):
        locs[numeric(v)].append(j)
    env={}
    def walk(x,line):
        if isinstance(x,ast.Name):return env[x.id]
        if isinstance(x,ast.Constant)and type(x.value)in (int,float):
            s=ast.get_source_segment(line,x)
            z=numeric(s)
            origins=locs[z]
            return s,('q'+str(origins[0])if len(origins)==1 else s)
        if isinstance(x,ast.UnaryOp)and type(x.op)in (ast.USub,ast.UAdd):
            a,b=walk(x.operand,line)
            return (a,b)if isinstance(x.op,ast.UAdd)else('(-'+a+')','(-'+b+')')
        if isinstance(x,ast.BinOp) and type(x.op)in SYMBOL:
            u,v=walk(x.left,line);r,s=walk(x.right,line);op=SYMBOL[type(x.op)]
            if max(len(u)+len(r),len(v)+len(s))>400:raise ValueError('expansion')
            return '('+u+' '+op+' '+r+')','('+v+' '+op+' '+s+')'
        raise ValueError('operator')
    lines=[x.strip()for x in re.split(r'[;\n]',src)if x.strip()]
    if not 1<=len(lines)<=24:raise ValueError('program')
    for i,stmt in enumerate(lines):
        before,sep,expr=stmt.partition('=')
        line=(expr if sep else before).strip()
        v=walk(ast.parse(line,mode='eval').body,line)
        if sep:env[before.strip()]=v
        elif i!=len(lines)-1:raise ValueError('syntax')
    cmd,params=v
    if cmd.startswith('('):
        cmd,params=cmd[1:-1],params[1:-1]
    if not re.search(r' [+\-*/] ',cmd):raise ValueError('no_op')
    if calculator(cmd)!=original:raise ValueError('roundtrip')
    ref=sorted({int(u)for u in re.findall(r'q(\d+)',params)})
    vals=re.findall(r'(?<!\w)(?:\d+(?:\.\d*)?|\.\d+)',params)
    work=dict(cmd=cmd,template=params,slots=ref,constants=vals)
    if instantiate(work,q)!=cmd:
        if calculator(instantiate(work,q))!=original:raise ValueError('slot')
    return work
def instantiate(work,q):
    loc=numbers(q)
    return re.sub(r'q(\d+)',lambda t:loc[int(t[1])][-1],work['template'])
def program(s):
    assert s['tool'] and readout2(s['text'],'free')==s['pred']
    try:return decompose(s['text'],s['q']),None
    except (ValueError,KeyError,SyntaxError,ZeroDivisionError,OverflowError)as e:
        return None,str(e)[:23]
def library(m,mode,seed=250,split='init'):
    src=program_path(m,mode,seed,split)
    d=read(src)
    out=[];bad=collections.Counter()
    for s in d['bank']:
        if not s['tool']:continue
        x,o=program(s)
        if o:bad[o]+=1;continue
        assert str(calculator(x['cmd']))==s['pred']
        out.append(dict(uid=s['uid'],q=s['q'],text=x['cmd'],pred=s['pred'],role=s['role'],tool=1,
                        template=x['template'],slots=x['slots'],constants=x['constants']))
    stats=dict(solved=len(d['bank']),attempts=d['summary']['calls'],tools=d['summary']['tool_pass'],
               usable=len(out),linked=sum(len(s['slots'])>=1 for s in out),two=sum(len(s['slots'])>=2 for s in out),
               full=sum(len(s['slots'])>=2 and not s['constants']for s in out))
    assert stats['usable']+sum(bad.values())==stats['tools']
    return dict(model=m,mode=mode,seed=seed,source=sha(src),summary=stats,
                skipped=dict(bad),bank=out)
def file(m,mode,seed=250,split='init'):
    return OUT/f'compiled_{split}_{m}_{seed}_{mode}.json'
def test():
    q='There are 8 baskets of 4 apples and one extra. What is the total?'
    r=decompose('CALC: x=8*4\nb=1+x',q)
    assert r['template']=='1 + (q0 * q1)'and r['slots']==[0,1]
    new=substitute(q,{0:381,1:126})
    assert calculator(instantiate(r,new))==1+381*126
    q='A 6 pack and 6 more cost $4.'
    assert decompose('6+4',q)['template']=='6 + q2'
    assert decompose('x = 7 * 9\nb = 2 + 8',q)['cmd']=='2 + 8'
    assert decompose('X=3/7\nY=X*14',q)['cmd']=='(3 / 7) * 14'
    print('compiler checks passed')
if __name__=='__main__':
    from solver_report import csvout
    test()
    rows=[]
    for m in sys.argv[1:]:
        for u in ('yes','no','mix','up','down','uniform','best','tool','text'):
            d=library(m,u)
            write(file(m,u),d)
            print(m,u,*d['summary'].values(),d['skipped'],flush=True)
            rows.append(dict(model=m,mode=u,**d['summary']))
    csvout(OUT/f'compile252_{"_".join(sys.argv[1:])}.csv',rows)

