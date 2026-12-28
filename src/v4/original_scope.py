"""Run the majority test for all five original scalar panels."""

import argparse
import ppe
from . import champion_cohort as bank, champion_scope as run


def collect(task, check):
    rows, names, den = bank.ref.cc.matrices(bank.ROOT_PPE, task, "official")
    key = "original_" + task
    bank.enroll(
        key,
        [v for v, _, _ in rows],
        names,
        den,
        [i for _, i, _ in rows],
        check,
    )
    run.summarize(key, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    assert all(k in ppe.TASKS for k in a.task)
    for t in a.task:
        collect(t, a.check)
