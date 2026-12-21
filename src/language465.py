"""Authored English conditions. Each item is a pair of meanings, each meaning has two renderings."""
def texts(d):
    a,b,e,f=d.entity,d.event,d.a,d.b
    V=d.value.replace('_',' ');loc=d.site
    t,n=d.T,d.day
    A,B=d.tag,d.mark
    return [
    # Count and scope.
    ((f'with at least two {f}',f'There must be two or more {f}.'),
     (f'with more than two {f}',f'The number of {f} must exceed two.')),
    ((f'with at least one {b} and every {b} verified',f'Require one or more {f}, all of them verified.'),
     (f'with at least one {b} verified',f'One verified {b} is enough, regardless of the others.')),
    ((f'with exactly one class {A} {b}',f'The count of class {A} {f} must be one.'),
     (f'with at most one class {A} {b}',f'Allow zero or one class {A} {b}.')),
    ((f'with one or more {f}, all recording at least {t} {V}',f'Require a nonempty history whose minimum number of {V} per {b} is {t} or higher.'),
     (f'with one or more {f}, all recording more than {t} {V}',f'Require a nonempty history whose minimum number of {V} per {b} is strictly above {t}.')),
    ((f'with both a class {A} {b} and a class {B} {b}',f'Classes {A} and {B} must each occur among the {f}.'),
     (f'with a class {A} {b} or a class {B} {b}, or both',f'At least one {b} must belong to either class {A} or class {B}.')),
    # Negation.
    ((f'with no class {A} {b}',f'Exclude any {a} that has a {b} in class {A}. Include those with no {f}.'),
     (f'with a {b} outside class {A}',f'At least one {b} must have a class other than {A}.')),
    ((f'with no verified {b} recording at least {t} {V}',f'Reject a {a} only if some verified {b} has {t} or more {V}.'),
     (f'with an unverified {b} recording at least {t} {V}',f'At least one {b} with {t} or more {V} must lack verification.')),
    ((f'with at least one unverified {b}',f'There must be {f} and they must not all be verified.'),
     (f'with at least one {b} and no verified {f}',f'There must be {f} and none can be verified.')),
    ((f'with no {f}',f'Only include a {a} if its {b} history is empty.'),
     (f'with no verified {f}',f'Exclude any {a} that has even one verified {b}. An empty history qualifies.')),
    ((f'with at least one {b} and no {b} below its {a} target in {V}',f'The {a} must have {f}. The fewest {V} in any one of them must meet or exceed its target.'),
     (f'with at least one {b} meeting or exceeding its {a} target in {V}',f'The largest number of {V} in a single {b} must reach the target for that {a}.')),
    # Time.
    ((f'with a {b} before day {n}',f'At least one {b} must predate day {n}.'),
     (f'with a {b} on or before day {n}',f'The earliest {b} must be no later than day {n}.')),
    ((f'with a verified {b} after day {n}',f'Some verified {b} must fall strictly later than day {n}.'),
     (f'with a verified {b} before day {n}',f'Some verified {b} must fall strictly earlier than day {n}.')),
    ((f'whose first {b} was verified',f'The earliest {b} by day must have verified status.'),
     (f'whose last {b} was verified',f'The most recent {b} by day must have verified status.')),
    ((f'with some class {A} {b} before some class {B} {b}',f'There must be a class {B} {b} later than at least one class {A} {b}.'),
     (f'with classes {A} and {B} present and every class {A} {b} before every class {B} {b}',f'There must be {f} in classes {A} and {B}. The last in class {A} must precede the first in class {B}.')),
    ((f'whose first class {A} {b} was verified',f'Considering only class {A}, the earliest {b} must be verified.'),
     (f'with a verified class {A} {b} at any time',f'Considering only class {A}, there must be a verified {b}, regardless of date.')),
    # Aggregation and grouping.
    ((f'averaging at least {t} {V} per {b}',f'The mean number of {V} over all {f} must be {t} or more.'),
     (f'totaling at least {t} {V} across {f}',f'The sum of {V} over all {f} must be {t} or more.')),
    ((f'with class {A} {f} using at least two different {loc} codes',f'Count distinct {loc} codes among class {A} {f} only. Require two or more.'),
     (f'with two or more class {A} {f}, even with the same {loc} code',f'Require at least two class {A} {f}. The {loc} codes need not differ.')),
    ((f'with at least two {f} sharing one {loc} code',f'For at least one {loc} code, the {b} count must reach two or more.'),
     (f'with exactly two {f} for some single {loc} code',f'For at least one {loc} code, the {b} count must equal two.')),
    ((f'with at least {t} total {V} from verified {f}',f'Sum the {V} from verified {f} alone. Require a total of {t} or more.'),
     (f'with at least {t} total {V} from unverified {f}',f'Sum the {V} from unverified {f} alone. Require a total of {t} or more.')),
    ((f'with at least two verified {f}',f'Require two or more {f} with verified status.'),
     (f'with more verified than unverified {f}',f'The verified {b} count must be strictly greater than the unverified count.')),
    # Event and entity binding.
    ((f'with at least one {b} that is both verified and worth at least {t} {V}',f'Some verified {b} must itself record {t} or more {V}.'),
     (f'with a verified {b} and a {b} worth at least {t} {V}, possibly different {f}',f'Require verification on some {b} and at least {t} {V} on some {b}. These may coincide or differ.')),
    ((f'with a {b} exactly matching the {a}’s own target in {V}',f'Some {b} must record exactly the number of {V} specified by the target for that {a}.'),
     (f'with a {b} exactly matching a fixed target of {t} {V}',f'At least one {b} must record exactly {t} {V}, regardless of the {a} target.')),
    ((f'with class {A} and class {B} {f} sharing a {loc}',f'Find a pair of {f}, one in class {A} and one in class {B}, with matching {loc} codes.'),
     (f'with a class {A} {b} and a class {B} {b} with different {loc} codes',f'Find a pair of {f}, one in class {A} and one in class {B}, with unequal {loc} codes.')),
    ((f'with a verified {b} in class {A} after day {n}',f'At least one verified {b} later than day {n} must be from class {A}.'),
     (f'with a verified {b} outside class {A} after day {n}',f'At least one verified {b} later than day {n} must come from a class other than {A}.')),
    ((f'with two distinct {f} recording the same number of {V}',f'There must be a repeated value of {V} across {f}.'),
     (f'with two distinct {f} recording different numbers of {V}',f'The {V} values must vary from one {b} to another within the history.')),
    # Conditional rules.
    ((f'with at least one verified {b}, plus every exempt {a} regardless of {f}',f'All exempt {e} qualify. All others need a verified {b}.'),
     (f'with at least one verified {b}, excluding every exempt {a}',f'No exempt {a} qualifies. All others need a verified {b}.')),
    ((f'with no unverified {f} except possibly in class {A}',f'Every {b} outside class {A} must be verified. An empty history qualifies.'),
     (f'with no unverified {f} except possibly in class {B}',f'Every {b} outside class {B} must be verified. An empty history qualifies.')),
    ((f'for which each {b} with at least {t} {V} must be verified, allowing empty histories',f'Exclude a {a} only if an unverified {b} has {t} or more {V}.'),
     (f'for which each verified {b} must have at least {t} {V}, allowing empty histories',f'Exclude a {a} only if a verified {b} has fewer than {t} {V}.')),
    ((f'with at least two verified {f} if not exempt and at least one verified {b} if exempt',f'Require one or more verified {f} for exempt {e} and two or more for others.'),
     (f'with at least one verified {b} if not exempt and at least two verified {f} if exempt',f'Require two or more verified {f} for exempt {e} and one or more for others.')),
    ((f'with a {b} meeting the {a} target in {V} or exceeding it, lowering the target by 2 for exempt {e}',f'For exempt {e}, require some {b} with {V} at least target minus 2. For others use the unmodified target as the minimum.'),
     (f'with a {b} meeting the {a} target in {V} or exceeding it, raising the target by 2 for exempt {e}',f'For exempt {e}, require some {b} with {V} at least target plus 2. For others use the unmodified target as the minimum.'))
    ]
def instruction(d,i,side,paraphrase):
    a=texts(d)[i][side][int(paraphrase)]
    if paraphrase:return f'Which {d.a} qualify? {a} Return only their IDs, with no duplicates.'
    return f'List the IDs of {d.a} {a}. Return each ID just once.'
