"""Compare the exact join with a brute-force oracle and run deterministic grade fixtures."""

import random
from fractions import Fraction
from itertools import combinations
from v4.recognition_registry import near, norm, canonical_url
from v4.math_data import boxed, numeric
from v4.recognition_trace import rewrite


def check():
    assert canonical_url(
        "https://codeforces.com/contest/101/problem/A"
    ) == canonical_url("https://codeforces.com/problemset/problem/101/A?x=9")
    assert norm("1+2") != norm("1−2") == norm("1 - 2")
    assert norm(r"\frac{1}{2}") != norm(r"\frac{1}{3}")
    rng = random.Random(253001)
    texts = [
        "abcdefghi",
        "abcdefghij",
        "abcdefgh",
        "甲乙丙丁戊己庚辛壬癸",
        "甲乙丙丁戊己庚辛壬",
    ]
    for _ in range(25):
        s = "".join(rng.choices("abc1234+−?!zλ", k=rng.randint(20, 200)))
        texts += [s, s[1:], s[2:-3], s + "8", s[:15] + "b" + s[16:], s[4:-2]]
    grams = [{s[j : j + 6] for j in range(len(s) - 5)} for s in texts]
    expected = {
        (i, j)
        for i, j in combinations(range(len(texts)), 2)
        if Fraction(len(grams[i] & grams[j]), len(grams[i] | grams[j]))
        >= Fraction(4, 5)
    }
    got = [tuple(sorted(pair)) for pair in near(texts)]
    assert set(got) == expected and len(got) == len(expected)
    assert (0, 1) in expected
    for x, y in [
        (r"\boxed{1/2}", "1/2"),
        (r"\boxed{0.50}", "1/2"),
        (r"\boxed{1}\boxed{-\frac{4}{2}}", "-2"),
        (r"\boxed{3}\boxed{1", None),
        (r"\boxed{1/0}", None),
        (r"\boxed{2\pi}", None),
        ("4", None),
    ]:
        assert numeric(boxed(x)) == y
    example = "Solution 1 is correct. Judgment: [1]"
    assert rewrite(rewrite(example, [1, 0]), [1, 0]) == example
    try:
        rewrite("Judgment: [2]", [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("bad reference accepted")
    print(
        "passed",
        len(expected),
        "of",
        len(texts) * (len(texts) - 1) // 2,
        "matches, plus grading and reference fixtures",
    )


if __name__ == "__main__":
    check()
