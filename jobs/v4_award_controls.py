"""The independent, predeclared 6 × 4 × 2 control block for the ICE dispatcher."""


def tasks(node, work, out):
    home = out / "controls"
    module = "python3 -m v4.award_control"
    yield node(
        "tab-fixture", home / "fixture.json", 14, module + " fixture", device="cpu"
    )
    students = ("qwen3", "o37")
    for key in students:
        yield node(
            "tab-p-" + key,
            home / f"probe-{key}.json",
            20,
            module + " probe " + key,
            ["tab-fixture"],
        )
    yield node(
        "tab-match",
        home / "match.json",
        8,
        module + " match",
        ["tab-p-" + k for k in students],
        "cpu",
    )
    parents = []
    for seed in range(259201, 259205):
        for kind in ("live", "failed", "excluded"):
            for k in students:
                for s in (0, 1):
                    arm = f"{kind}-{s}"
                    run = f"{k}-{arm}-{seed}"
                    name = "tab-" + run
                    parents.append(name)
                    yield node(
                        name,
                        home / run / "complete.json",
                        105,
                        f"{module} fit {k} {arm} {seed}",
                        ["tab-match", "smoke-qwen3", "smoke-o37"],
                        "h100" if (seed + students.index(k)) % 2 else "h200",
                    )
    yield node(
        "tab-report",
        home / "report.json",
        38,
        "python3 -m v4.award_table_report",
        parents,
        "cpu",
    )
