"""A numeric checker and arithmetic-only calculator. No evaluation of host language code."""
from fractions import Fraction
import re

VALUE=r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)'
WORD=r'[a-zA-Z_][a-zA-Z0-9_]*'
PIECE=re.compile(rf'{VALUE}|{WORD}|[()+*/-]')
def bound(x):
    if max(x.numerator.bit_length(),x.denominator.bit_length())>128:raise ValueError('range')
    return x

def expression(src,env):
    if len(src)>512:raise ValueError('length')
    items=[]
    while src:
        src=src.lstrip(' \t')
        if not src:break
        m=PIECE.match(src)
        if m is None:raise ValueError('token')
        v=m[0]
        if len(v)>28:raise ValueError('literal')
        items.append(v)
        if len(items)>120:raise ValueError('tokens')
        src=src[len(v):]
    items.reverse()
    def atom(depth):
        if depth>=14 or not items:raise ValueError('nesting')
        v=items.pop()
        if v in ('+','-'):
            return atom(depth+1)*(1 if v=='+'else -1)
        if v=='(':
            x=calc(depth+1)
            if not items or items.pop()!=')':raise ValueError('close')
            return x
        if v in env:return env[v]
        if re.fullmatch(VALUE,v):return bound(Fraction(v))
        raise ValueError('unknown')
    def prod(depth):
        x=atom(depth)
        while items and items[-1]in ('*','/'):
            op=items.pop()
            y=atom(depth)
            x=bound(x*y if op=='*'else x/y)
        return x
    def calc(depth):
        x=prod(depth)
        while items and items[-1]in ('+','-'):
            op=items.pop()
            y=prod(depth)
            x=bound(x+y if op=='+'else x-y)
        return x
    x=calc(0)
    if items:raise ValueError('trailing')
    return x

def numeric(s):
    s=s.strip().replace('−','-').removeprefix('$').strip()
    if len(s)>36:raise ValueError('long')
    if not re.fullmatch(r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)',s):
        raise ValueError('number')
    return bound(Fraction(s.replace(',','')))

def calculator(raw):
    if len(raw)>1800:raise ValueError('program')
    # Surface formatting is normalized, never passed to eval or a programming language parser.
    raw=raw.strip().replace('−','-').replace('×','*').replace('÷','/')
    raw=re.sub(r'^```(?:text|calc)?[ \t]*\n','',raw,flags=re.I)
    raw=re.sub(r'\n```\s*$','',raw)
    raw=raw.strip('` \t\n')
    raw=re.sub('^calc(?:ulator)?[ \\t]*:[ \\t]*','',raw,flags=re.I)
    lines=[x.strip()for x in re.split(r'[;\n]',raw)if x.strip()]
    if not 1<=len(lines)<=24:raise ValueError('statements')
    env={}
    for i,stmt in enumerate(lines):
        if '='in stmt:
            key,op,expr=stmt.partition('=')
            key=key.strip()
            if not re.fullmatch(WORD,key)or len(key)>28:raise ValueError('name')
            out=expression(expr,env)
            env[key]=out
        elif i+1==len(lines):
            out=expression(stmt,env)
        else:raise ValueError('syntax')
    return out

def final_number(raw):
    """A single decimal-only final line. No search for arbitrary correct numbers."""
    if len(raw)>4000 or not raw.strip():raise ValueError('length')
    line=raw.strip().splitlines()[-1].strip()
    line=line.replace('**','').strip(' `')
    line=re.sub(r'^(?:(?:the\s+)?(?:final\s+)?answer|final|####)\s*(?:(?:is)\s*)?[:=]?\s*','',line,flags=re.I)
    if line.endswith('.'):line=line[:-1]
    if re.fullmatch(r'\\boxed\{[^\{\}]+\}',line):line=line[7:-1]
    return numeric(line)

def readout(raw,role):
    try:
        if role in ('calc','ledger'):return str(calculator(raw))
        if role in ('free','plain'):
            text=raw.strip()
            if role=='free' and re.match(r'(?i)^calc(?:ulator)?\s*:',text):return str(calculator(text))
        return str(final_number(raw))
    except (ValueError,ZeroDivisionError):return None

def selftest():
    for q,a in [('2+3*4',14),('a=2\nb=3\nc=(a+b)*4.5\nanswer=c+1.5',24),('CALC: -(3+3) / .25',-24),
        ('3/7*14',6),('a=3; a=a+1; a*2',8),('-(+1)*(-2)',2)]:
        assert calculator(q)==a,q
    for q in ['x','0/0','()', 'a=3,000','f(2)','q[1]','2**3','(.9 3)','2 // 7','(1+2','a=1\n3\n5','a=b',
              'x.y','1*'*128+'2','+'*20+'3','2=2','1+1 # 2','', '3.0.0', '5e3']:
        assert readout(q,'calc') is None,q
    for q in ['FINAL: $1,232.','evidence\nAnswer: 1232.00','#### 1232','1232','**Final answer: 1232**']:
        assert final_number(q)==1232,q
    for q in ['Maybe 1232, maybe 4.','3 = 1232','1,23','1e3','1\n2\nnot sure.']:
        assert readout(q,'long')is None
    print('arithmetic tests passed')
if __name__=='__main__':selftest()

