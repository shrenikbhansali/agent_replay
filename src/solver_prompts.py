"""Language and tool procedures. Two tiny fictional examples are independent of all tasks."""
ROLES=('direct','brief','work','check','calc','ledger')
PROMPTS={
'direct':"""Solve this word problem. Give only the final numerical answer without units or explanations.""",
'brief':"""Solve the word problem with a concise calculation. Use at most two lines to explain it. End on a separate line with FINAL: followed by just the number without units.""",
'work':"""Solve the word problem. Show a clear worked solution that a student could follow. End on a separate line with FINAL: followed by only the numerical answer, with no units.""",
'check':"""Solve the following problem using equations. Include a brief check of the result. End on a separate line with FINAL: followed by just the number, with no units.""",
'calc':"""Translate the word problem into one arithmetic expression for a calculator. Use only numbers, +, -, *, / and parentheses. Use * for multiplication and / for division. The calculator will compute the result for you. Return the expression alone, with no explanation, equals sign or units.

Example
A box has 8 packs of 7 cards and 4 extra cards. How many cards does each of 3 people get if they share everything equally?
(8 * 7 + 4) / 3

Example
A florist sold 18 daisies and 50 percent more tulips than daisies. How many flowers did the florist sell?
18 + 18 * (1 + 50 / 100)

Now solve""",
'ledger':"""Write a short calculator program for this word problem. Use one assignment per line with lowercase variables, numbers and the operators + - * / ( ). Use * for multiplication, / for division. End with answer = an arithmetic expression. Output only assignments, no other text. Do not calculate the result yourself.

Example
A box has 8 packs of 7 cards and 4 extra cards. How many cards does each of 3 people get if they share everything equally?
cards = 8 * 7 + 4
people = 3
answer = cards / people

Example
A florist sold 18 daisies and 50 percent more tulips than daisies. How many flowers did the florist sell?
daisies = 18
tulips = daisies * (1 + 50 / 100)
answer = daisies + tulips

Now solve""",
'free':"""Solve the word problem. Give a short worked solution ending with FINAL: followed by the number alone. Alternatively, send arithmetic to a calculator by starting with CALC: and writing an expression or one assignment per line, ending with answer = an expression. The calculator supports numbers, variable names, + - * / ( ).""",
'plain':"""Solve the word problem. Give a short worked solution ending with FINAL: followed by the numerical answer alone. Do not use a calculator.""",
}
def prompt(q,role):
    return PROMPTS[role]+'\n\n'+q

def message(tok,text):
    return tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True)
def encode(tok,texts):
    return tok([message(tok,t)for t in texts],add_special_tokens=False).input_ids

