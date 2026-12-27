"""Isolate the two observable APPS checks from outcomes on all other tests."""

from . import python_eval


def displayed(code, name, inputs, outputs):
    assert len(inputs) == len(outputs) == 2
    status, rows = python_eval.run(code, name, inputs)
    if status != "returned":
        return 0
    try:
        return int(
            all(
                x[0] == 1 and python_eval.equivalent(x[1], y, True)
                for x, y in zip(rows, outputs, strict=True)
            )
        )
    except RecursionError:
        return 0


def score(code, case):
    # This is the only flag the selection policy observes. Use a separate
    # interpreter invocation before the two independent full-suite executions.
    shown = displayed(code, case["name"], case["inputs"][:2], case["outputs"][:2])
    primary = python_eval.grade(code, case)
    repeated = python_eval.grade(code, case)
    stable = primary == repeated
    full_prefix = primary.pop("visible")
    return dict(
        **primary,
        visible=shown,
        full_prefix=full_prefix,
        prefix_disagreement=int(shown != full_prefix),
        replay=repeated["pass"],
        stable=int(stable),
    )
