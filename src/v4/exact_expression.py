"""Numeric expressions only. Two grammars, exact values, no code execution.

Bounded ASCII text, no scientific notation, thousands separators, or implicit
multiplication. Fractions use ordinary division. Only binary operations count
as arithmetic steps. A leading unary minus on a parenthesized final result
may give a different final answer, which we store separately.
"""

from fractions import Fraction
from collections import namedtuple
from operator import add, sub, mul, truediv
import re

Expression = namedtuple("Expression", "status final steps literals")
LEX = re.compile(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+|[()+*/-]|[ \t\r\n]+")
BINARY = {"+": add, "-": sub, "*": mul, "/": truediv}


class Reject(ValueError):
    pass


def recursive(s):
    """Recursive descent with an explicit postorder list."""
    tok = []
    pos = 0
    while pos < len(s):
        m = LEX.match(s, pos)
        if m is None:
            raise Reject()
        t = m[0]
        pos = m.end()
        if not t.isspace():
            if len(t) > 64:
                raise Reject()
            tok.append(t)
    if len(tok) > 192:
        raise Reject()
    k = 0
    leaves = []

    def peek():
        return tok[k] if k < len(tok) else None

    def atom():
        nonlocal k
        op = peek()
        if op is None:
            raise Reject()
        k += 1
        if op in ("+", "-"):
            return ("u" + op, atom())
        if op == "(":
            tree = expression()
            if peek() != ")":
                raise Reject()
            k += 1
            return tree
        if op in {")", "*", "/"}:
            raise Reject()
        x = Fraction(op)
        leaves.append(x)
        return x

    def term():
        nonlocal k
        value = atom()
        while peek() in ("*", "/"):
            token = peek()
            k += 1
            value = (token, value, atom())
        return value

    def expression():
        nonlocal k
        value = term()
        while peek() in ("+", "-"):
            token = peek()
            k += 1
            value = (token, value, term())
        return value

    tree = expression()
    if k != len(tok):
        raise Reject()
    trace = []

    def solve(x):
        if isinstance(x, Fraction):
            return x
        if len(x) == 2:
            z = solve(x[1])
            return z if x[0] == "u+" else -z
        z = BINARY[x[0]](solve(x[1]), solve(x[2]))
        trace.append(z)
        return z

    return solve(tree), trace, leaves


def postfix(s):
    """Independent character scanner, operator stack, and fraction evaluator."""
    queue = []
    operators = []
    prec = {"~": 3, "#": 3, "*": 2, "/": 2, "+": 1, "-": 1, "(": 0}
    pos = 0
    n = 0
    expect = True
    constants = []
    while pos < len(s):
        c = s[pos]
        pos += 1
        if c in " \t\n\r":
            continue
        n += 1
        if n > 192:
            raise Reject()
        if c in "0123456789.":
            if not expect:
                raise Reject()
            start = pos - 1
            while pos < len(s) and s[pos] in "0123456789.":
                pos += 1
            digits = s[start:pos]
            if len(digits) > 64 or digits.count(".") > 1 or digits[-1] == ".":
                raise Reject()
            a, _, b = digits.partition(".")
            v = Fraction(int(a + b), 10 ** len(b))
            queue.append(v)
            constants.append(v)
            expect = False
        elif c == "(":
            if not expect:
                raise Reject()
            operators.append(c)
        elif c == ")":
            if expect:
                raise Reject()
            while operators and operators[-1] != "(":
                queue.append(operators.pop())
            if not operators:
                raise Reject()
            operators.pop()
        elif expect:
            if c not in "+-":
                raise Reject()
            operators.append("#" if c == "+" else "~")
        else:
            if c not in "+-*/":
                raise Reject()
            while operators and prec[operators[-1]] >= prec[c]:
                queue.append(operators.pop())
            operators.append(c)
            expect = True
    if expect or "(" in operators:
        raise Reject()
    queue.extend(reversed(operators))
    stack = []
    values = []
    for item in queue:
        if isinstance(item, Fraction):
            stack.append(item)
        elif item == "~":
            stack[-1] = -stack[-1]
        elif item == "#":
            continue
        else:
            b = stack.pop()
            a = stack.pop()
            if item == "+":
                x = a + b
            elif item == "-":
                x = a - b
            elif item == "/":
                x = a / b
            else:
                assert item == "*"
                x = a * b
            values.append(x)
            stack.append(x)
    assert len(stack) == 1
    return stack[0], values, constants


def parse(text, ended=True):
    def fail(code):
        return Expression(code, None, [], [])

    if not ended:
        return fail("capped")
    if not text.strip():
        return fail("empty")
    if len(text) > 400:
        return fail("oversize")

    def run(fn):
        try:
            x, ops, const = fn(text)
        except Reject:
            return fail("syntax")
        except ZeroDivisionError:
            return fail("undefined")
        return Expression("expression" if ops else "number", x, ops, const)

    a = run(recursive)
    b = run(postfix)
    assert a == b, "independent arithmetic interpreters disagree"
    return a
