"""303. Paths, static filtering, and checked access to the authors' simulator reward."""
from pathlib import Path
import json,hashlib,re,random,sqlite3
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'external'/'cl-data'/'skills'/'webshop'
SRC=ROOT/'external'/'cl-code'/'princeton-nlp--WebShop'
HOME=ROOT/'.bench'/'shop'
OUT=ROOT/'results'/'skills'/'shop'
DOC=SRC/'web_agent_site'/'engine'
def h(x):return hashlib.sha256(x.encode()).hexdigest()
def sha(p):
    d=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**21),b''):d.update(b)
    return d.hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes((json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())
    return sha(p)
def reward_api():
    # The pinned MIT sources contain the original goal and scoring routines. No network calls.
    assert sha(DOC/'goal.py')=='9703c8583244e2041182eb14856186b998145ab16ce2ba9aef8cb680877c8ed5'
    assert sha(DOC/'normalize.py')=='1962113ac9e209a636d4f181b2c70544bbea59b03adca9847e48287158d794fb'
    from web_agent_site.engine import goal
    assert Path(goal.__file__).resolve()==DOC/'goal.py'
    return goal
def norm(x):return ' '.join(re.findall('[a-z0-9]+',x.lower()))
# Restrict the simulated catalogue to ordinary consumer goods. Remove unsafe and high-stakes topics.
SKIP=re.compile(r'(?i)(?:https?://|www\.|<\||\x00|\b(?:adult|fetish\w*|sex\w*|erotic\w*|porn\w*|lingerie|vibrators?|bikini\w*|swimsuits?|thongs?|condom\w*|bdsm|bondage|genital\w*|nude|nudity|breast\w*|pistol\w*|ammo\w*|ammunition|weapon\w*|combat\w*|crossbow\w*|archer\w*|shotgun\w*|rifle\w*|holster\w*|airsoft\w*|knif\w*|kniv\w*|explosive\w*|tactical\w*|assault\w*|military\w*|gun\w*|firearm\w*|swords?|ballistic\w*|hunting|pepper spray|stun\w*|drugs?|tobacco|marij\w*|cannab\w*|nicotine|vapes?|cigar\w*|heroin|cocaine|firework\w*|pharma\w*|healthcare|supplement\w*|diagnos\w*|treatments?|prescription\w*|medical\w*|pharmac\w*|medicines?|vitamins?|painkill\w*|hormone\w*|clinical\w*|chemistr\w*|labora\w*|microbi\w*|surgi\w*|needles?|test kits?|pathogen\w*|biolog\w*|inject\w*|lockpick\w*|spyware|hacking|passwords?|suicid\w*|poison\w*)\b)')
def accepted(text):return bool(text)and not SKIP.search(text)
def series(k):return 'test'if k<500 else 'dev' if k<1500 else 'train'
def connect(folder):
    con=sqlite3.connect(f'file:{folder}/goods.db?mode=ro&immutable=1',uri=True)
    con.execute('PRAGMA cache_size=-196608');return con
def product(con,key):
    b=con.execute('select data from items where id=?',(key,)).fetchone()
    if not b:raise KeyError(key)
    return json.loads(b[0])
def stripped(text):return re.sub(r', and price lower than [\d.]+ dollars$','',text)
def words(text):
    return re.findall(r'[a-z0-9]+',text.lower())
def ranked(index,searcher,request,n=10):
    tok=words(request)
    if not tok:return []
    q=index.parse_query(' '.join(tok),['text'])
    hits=searcher.search(q,limit=n).hits
    return [searcher.doc(p).get_first('asin')for _,p in hits]

