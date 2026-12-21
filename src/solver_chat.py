"""Few-shot solver library and an explicit text-or-calculator deployment interface."""
import re
from solver_tools import numeric,calculator,final_number
from solver_prompts import ROLES
STYLES={
    'direct':'Give only the number. Do not include any other text.',
    'brief':'Give a short calculation and finish with FINAL: followed by the number alone.',
    'work':'Give a clear worked solution. Finish with FINAL: followed by the number alone.',
    'check':'Solve using equations, briefly check the solution, then write FINAL: followed by the number alone.',
    'calc':'Send one expression to the calculator. Use numbers, + - * / ( ) only. Do not include words or an equals sign.',
    'ledger':'Send assignments to the calculator. Use one assignment per line, numbers, variables and + - * / ( ). End with answer = an expression. No other text.',
    'free':'Give a solution ending with FINAL: followed by the number alone. You can instead use the calculator by starting with CALC: and writing an expression or assignments on separate lines using numbers, variables and + - * / ( ).',
    'plain':'Give a solution ending with FINAL: followed by the number alone.',
}
Q1='A box has 8 packs of 7 cards and 4 extra cards. How many cards does each of 3 people get if they share everything equally?'
Q2='A florist sold 18 daisies and 50 percent more tulips than daisies. How many flowers did the florist sell?'
EX={
    'direct':['20','45'],
    'brief':['(8 * 7 + 4) / 3 = 20 cards each.\nFINAL: 20',
             '18 + 18 * 1.5 = 45 flowers.\nFINAL: 45'],
    'work':['The packs contain 8 * 7 = 56 cards. Including the extras, there are 56 + 4 = 60 cards. Dividing these equally among the three people gives 60 / 3 = 20 cards each.\nFINAL: 20',
            'There are 18 * 50 / 100 = 9 more tulips than daisies. So there are 18 + 9 = 27 tulips. The total is 18 + 27 = 45 flowers.\nFINAL: 45'],
    'check':['Let c be the number of cards per person. Then 3c = 8 * 7 + 4 = 60, so c = 20. Check: 3 * 20 - 4 = 56, enough for 8 packs of 7.\nFINAL: 20',
             'There are 18 daisies. The tulip count is 18 * 1.5 = 27 and the total is 18 + 27 = 45. Check: 27 - 18 = 9, which is half of 18.\nFINAL: 45'],
    'calc':['(8 * 7 + 4) / 3','18 + 18 * (1 + 50 / 100)'],
    'ledger':['cards = 8 * 7 + 4\npeople = 3\nanswer = cards / people',
              'daisies = 18\ntulips = daisies * (1 + 50 / 100)\nanswer = daisies + tulips'],
}
EX['free']=[EX['brief'][0],'CALC: '+EX['ledger'][1]]
EX['plain']=EX['brief']
def format_query(q,role):return STYLES[role]+'\n\n'+q
def history(q,role,examples=None):
    if examples is None:examples=list(zip((Q1,Q2),EX[role]))
    rows=[]
    for task,solution in examples:
        rows.extend([dict(role='user',content=format_query(task,role)),dict(role='assistant',content=solution)])
    rows.append(dict(role='user',content=format_query(q,role)))
    return rows
def encode_chat(tok,qs,role,ex=None):
    assert ex is None or len(ex)==len(qs)
    texts=[tok.apply_chat_template(history(q,role,ex[i]if ex is not None else None),
                tokenize=False,add_generation_prompt=True)for i,q in enumerate(qs)]
    return tok(texts,add_special_tokens=False).input_ids

def text_value(raw):
    if len(raw)>4000:raise ValueError('length')
    text=raw.strip().replace('**','').replace(r'\,','').strip()
    markers=list(re.finditer(r'(?i)\bfinal(?:\s+answer)?\s*(?:is\s*)?[:=]\s*|####\s*',text))
    if markers:text=text[markers[-1].end():].strip()
    boxed=list(re.finditer(r'\\boxed\{([^{}]{1,38})\}',text))
    if boxed and not text[boxed[-1].end():].strip(' \t\n\\])$.!'):return numeric(boxed[-1][1])
    text=text.replace(r'\(','').replace(r'\)','').replace(r'\[','').replace(r'\]','').strip()
    if text.endswith('$'):text=text[:-1]
    if markers and '\n'in text:raise ValueError('multiple')
    return final_number(text)
def readout2(raw,role):
    try:
        if role in ('ledger','calc')or (role=='free'and re.match(r'(?i)^\s*calc(?:ulator)?\s*:',raw)):
            return str(calculator(raw))
        return str(text_value(raw))
    except (ValueError,ZeroDivisionError):return None

def tests():
    for role in EX:
        assert [readout2(t,role)for t in EX[role]]==['20','45'],role
    for q in [r'A. FINAL: 12',r'\(\boxed{12}\)',r'\[ \boxed{12} \]',r'FINAL: \(12\)',r'The final answer is: 12']:
        assert readout2(q,'brief')=='12',q
    for q in ['abcd 33','3 = 1','FINAL: 42\n42','40+a','a=3\n4+2']:
        assert readout2(q,'brief')is None,q
    print('chat checks passed')
if __name__=='__main__':tests()

