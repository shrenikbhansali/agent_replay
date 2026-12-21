"""Schema vocabulary constraint for a SQLite SELECT subset. Alias binding is left to the model."""
from pathlib import Path
import sys,re,json
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'.grammar461'))
from llguidance import LLMatcher,LLExecutor
from llguidance.hf import from_tokenizer
BODY=r"""
start: ws query ws ";"? ws
query: core (S compound S core)* ordering? limit?
compound: "INTERSECT"i | "EXCEPT"i | "UNION"i (S "ALL"i)?
core: "SELECT"i S ("DISTINCT"i S)? project (comma project)* S "FROM"i S relation join* condition? grouping? having?
project: "*" | qualifier dot "*" | expr (S "AS"i S label)?
label: /[a-zA-Z_][a-zA-Z0-9_]*/ | quoted
relation: (tname | "(" ws query ws ")") (S ("AS"i S)? ALIAS)?
join: comma relation | S (jointype S)? "JOIN"i S relation (S "ON"i S expr)?
jointype: "INNER"i | "LEFT"i (S "OUTER"i)? | "CROSS"i | "NATURAL"i
condition: S "WHERE"i S expr
grouping: S "GROUP"i S "BY"i S expr (comma expr)*
having: S "HAVING"i S expr
ordering: S "ORDER"i S "BY"i S sort (comma sort)*
sort: (expr | SORT_ALIAS) (S ("ASC"i | "DESC"i))?
limit: S "LIMIT"i S INT (S "OFFSET"i S INT)?
expr: item (S ("AND"i|"OR"i) S item)*
item: ("NOT"i S)? pred
pred: arith tail? | "EXISTS"i ws "(" ws query ws ")"
tail: ws CMP ws arith | S ("NOT"i S)? more | S "IS"i S ("NOT"i S)? "NULL"i
more: ("LIKE"i|"GLOB"i) S arith | "IN"i ws "(" ws (query|sequence) ws ")" | "BETWEEN"i S arith S "AND"i S arith
arith: atom (ws OP ws atom)*
atom: column | literal | function | "(" ws (query | expr) ws ")" | cast | caseexpr
column: (qualifier dot)? cname
qualifier: tname | ALIAS
function: FN ws "(" ws ("DISTINCT"i S)? ("*"|sequence) ws ")"
sequence: expr (comma expr)*
cast: "CAST"i ws "(" ws expr S "AS"i S /(?i:real|integer|text|numeric|float|int)/ ws ")"
caseexpr: "CASE"i (S "WHEN"i S expr S "THEN"i S expr)+ (S "ELSE"i S expr)? S "END"i
literal: NUMBER | /'(?:[^'\n\r]|'')*'/ | "NULL"i | "TRUE"i | "FALSE"i
quoted: /"[^"\n\r]+"/
ALIAS: /[a-zA-Z][0-9]?|[a-zA-Z]{2,3}[0-9]?|[a-zA-Z]_[a-zA-Z]{1,4}/
SORT_ALIAS: /(?i:count|total|num|sum|average|avg|max|min|rank|cnt|number|amount)(?:_[a-zA-Z_]+)?/
FN: /(?i:count|min|max|sum|avg|total|nullif|ifnull|coalesce|round|lower|upper|abs|substr|substring|length|instr|trim|ltrim|rtrim|date|datetime|julianday|strftime|time|replace|char|typeof|group_concat)/
NUMBER: /[-+]?[0-9]+(\.[0-9]+)?/
INT: /[0-9]+/
CMP: "=" | "==" | ">" | "<" | "<>" | "!=" | "<=" | ">="
OP: "+" | "-" | "*" | "/" | "%" | "||"
S: /[ \n\r\t]+/
ws: S?
comma: ws "," ws
dot: ws "." ws
"""
def grammar(fields):
    def rule(name,tokens):
        vals=[]
        for t in sorted(set(tokens),key=str.lower):
            q=[f'"{t}"',f'[{t}]',chr(96)+t+chr(96)]
            if re.fullmatch(r'[A-Za-z_][0-9A-Za-z_]*',t):q.append(t)
            vals+=q
        return name+': '+' | '.join(json.dumps(x,ensure_ascii=False)+'i' for x in sorted(set(vals)))+'\n'
    return BODY+rule('tname',[x for x,y in fields['tables']])+rule('cname',[p for x,y in fields['tables'] for p,q in y])
def model(tok,vocab):
    return from_tokenizer(tok,n_vocab=vocab,eos_token=tok.eos_token_id)
def matcher(w,fields):
    g=grammar(fields)
    m=LLMatcher(w,g)
    if m.is_error():raise RuntimeError(m.get_error())
    return m
def test():
    from board461 import load
    from panelverify import tokenizer
    from collections import Counter
    tok=tokenizer('7');t=model(tok,100352)
    base=dict(tables=[['products',[('product_id','number'),('name','text'),('price','real')]],['orders',[('id','number'),('product_id','number')]]])
    tm=matcher(t,base)
    print('version',type(tm),tm.get_grammar_warnings()[:2])
    for label,seq in [(True,['SELECT * FROM products;', 'Select name, price FROM products WHERE price > 10 ORDER BY price DESC LIMIT 3;', 'SELECT COUNT(DISTINCT product_id) FROM orders;', "SELECT p.name FROM products AS p JOIN orders AS o ON p.product_id = o.product_id GROUP BY p.name HAVING count(*) > 1;", "SELECT name FROM products WHERE product_id NOT IN (SELECT product_id FROM orders)", "SELECT T1.name FROM products T1 WHERE T1.name = 'Alice';"]), (False,['SELECT x FROM products;', 'SELECT COUNT(*) FROM zoo;', 'DELETE FROM orders;', 'SELECT name FROM', 'SELECT name FROM products; ALTER TABLE products'])]:
        for s in seq:
            m=tm.deep_copy()
            ids=tok(s,add_special_tokens=False).input_ids+[tok.eos_token_id]
            n=m.validate_tokens(ids)
            print('test',label,n,len(ids),s,flush=True)
            assert (n==len(ids))==label,(s,n,len(ids))
    doc=load()
    match={db:matcher(t,obj)for db,obj in doc['fields'].items()}
    cases=[]
    for v in 'DM':
        [p]=(R/'runs').glob(f'replicate373_7_{v}_3731_*/M.jsonl')
        with p.open()as fp:
            for line in fp:
                z=json.loads(line)
                if z['uid'] not in doc['selected']:continue
                db=doc['selected'][z['uid']]['db'];y=z['ids']
                m=match[db].deep_copy()
                n=m.validate_tokens(y)
                if n<len(y):cases.append((db,tok.decode(y[:n]),tok.decode(y[n:n+3]),z['response']))
    print('excluded',len(cases),'of 512',Counter(db for db,*_ in cases))
    for x in cases[:12]:print(x[:3])
if __name__=='__main__':test()
