"""Display assignments for recognition-2. Inputs are accepted rows, never text.

Candidate IDs stay in acquisition order. Each output specifies which original
index appears first (0 or 1) and its printed number (1 or 2). The caller always
trains on the original selected candidate, even when the presentation changes.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, NamedTuple

from tiebench import hx


@dataclass(frozen=True)
class Accepted:
    problem: str
    category: str  # subject or code interface
    proposers: tuple[str, str]
    passes: tuple[bool, bool]
    selected: int  # immutable index into the original acquisition pair

    def __post_init__(self):
        if not (
            self.problem
            and self.category
            and len(self.proposers) == 2
            and all(self.proposers)
            and self.proposers[0] != self.proposers[1]
            and len(self.passes) == 2
            and all(type(p) is bool for p in self.passes)
            and type(self.selected) is int
            and self.selected in (0, 1)
            and self.passes[self.selected]
        ):
            raise ValueError("expected a verified choice from two distinct proposers")


class Display(NamedTuple):
    first: int
    number_first: int = 1

    def slot(self, candidate):
        return int(candidate != self.first)

    def number(self, candidate):
        return (3 - self.number_first) if self.slot(candidate) else self.number_first


@dataclass(frozen=True)
class Bank:
    phase: str
    domain: str
    bank: int

    def __post_init__(self):
        if (
            self.phase not in ("dev", "confirm")
            or self.domain not in ("math", "code")
            or type(self.bank) is not int
            or self.bank <= 0
        ):
            raise ValueError("invalid recognition-2 bank")

    def draw(self, key, stream):
        # One random ordering per bank, shared by students, teachers and fit seeds.
        parts = ["recognition-2", self.phase, self.domain, self.bank, key, stream]
        return int(hx(parts)[:16], 16)


def _groups(bank, rows, arms, stream):
    ids = [r.problem for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(
            "one nonempty accepted set per teacher and bank, one row per problem"
        )
    result = {a: dict.fromkeys(ids, Display(0)) for a in arms}
    strata = defaultdict(list)
    for row in rows:
        if not all(row.passes):
            strata[row.category, row.proposers[row.selected]].append(row)
    for group in strata.values():
        group.sort(key=lambda r: (bank.draw(r.problem, stream), r.problem))
    return result, strata


def controlled(bank, rows):
    """Return arm -> problem -> display, plus the complete-block ID set."""
    if bank.phase != "dev" or bank.bank != 1:
        raise ValueError("controlled screen uses development bank one")
    out, strata = _groups(
        bank, list(rows), ("N", "F", "Lst", "I1", "I2"), "screen-rank"
    )
    complete = set()
    for group in strata.values():
        for i, r in enumerate(group[: 4 * (len(group) // 4)]):
            slot, label_bit = divmod(i % 4, 2)
            left = 1 + (slot ^ label_bit)
            first = r.selected ^ slot
            key = r.problem
            complete.add(key)
            out["N"][key] = Display(first, left)
            out["F"][key] = Display(r.selected, left)
            out["Lst"][key] = Display(1 - r.selected, left)
            out["I1"][key] = Display(first, 1 + slot)
            out["I2"][key] = Display(first, 2 - slot)
    return out, complete


def _count(n, rate, u):
    # Shared randomized rounding makes assignments nested as the dose rises.
    expected = n * rate
    whole, remainder = divmod(expected.numerator, expected.denominator)
    return whole + (u * expected.denominator < remainder * (1 << 64))


def ordinary(
    bank, rows, *, dose=False, rates: Mapping[tuple[str, str], Fraction] | None = None
):
    """Ordinary numbering with common ranks. Missing strata match the balanced
    arm exactly and are returned explicitly for coverage reporting.
    Supply fractions from an independent trace, never from student outcomes.
    This computes assignments only. It does not approve any field claim.
    """
    if dose and (bank.phase != "dev" or bank.bank != 1 or rates is None):
        raise ValueError("Dmeas needs development bank one and measured rates")
    if not dose and bank.phase == "dev" and bank.bank not in (3, 4):
        raise ValueError("P2 needs development bank three or four")
    arms = ["D50", "D75", "Dmeas"] if dose else ["L", "S", "J0", "J1"]
    if rates is not None:
        if not rates or any(
            not isinstance(v, Fraction) or not 0 <= v <= 1 for v in rates.values()
        ):
            raise ValueError("supply exact exposure fractions in [0,1]")
        if not dose:
            if bank.phase != "confirm" or bank.domain != "math":
                raise ValueError("PublicRate is reserved for MATH confirmation")
            arms.append("PublicRate")
    out, strata = _groups(bank, list(rows), arms, "ordinary-rank")
    unsupported = set()
    for stratum, group in strata.items():
        n = len(group)
        u = bank.draw(stratum, "round")
        half = _count(n, Fraction(1, 2), u)
        if dose:
            counts = {"D50": half, "D75": _count(n, Fraction(3, 4), u)}
        else:
            counts = {
                "J0": half,
                "J1": sum(r.selected == 0 for r in group),
                "S": sum(bank.draw(r.problem, "redraw-count") % 2 for r in group),
            }
        if rates is not None:
            measured = "Dmeas" if dose else "PublicRate"
            if stratum in rates:
                counts[measured] = _count(n, rates[stratum], u)
            else:
                counts[measured] = half
                unsupported.update(r.problem for r in group)
        for arm, total in counts.items():
            for i, r in enumerate(group):
                out[arm][r.problem] = Display(r.selected ^ int(i >= total))
    if rates is not None and not set(strata).intersection(rates):
        raise ValueError("no shared exposure strata")
    return out, unsupported
