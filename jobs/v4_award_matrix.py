"""Only the development screen can advance the mixed-domain comparisons."""


def matrix(node, home):
    prefix = "runs/v4/award/mixed/"
    cmd = "python3 -m v4.award_matrix"
    report = "python3 -m v4.award_mixed_report"
    families = ("qwen3", "o37")
    groups = [f"mix-grade-train-{b}" for b in range(6)] + [
        "mix-grade-screen-0",
        "decide",
    ]
    checks = [[prefix + f"train-{b}.json", "release"] for b in range(6)]
    checks.extend(
        [[prefix + f"{part}.json", "release"] for part in ("decision", "screen-0")]
    )
    calibration = []
    for b in range(6):
        for k in families:
            name = f"compare-match-{k}-{b}"
            calibration.append(name)
            yield dict(
                node(
                    name,
                    home / f"masks-{k}-{b}.json",
                    70,
                    f"{cmd} match {k} {b}",
                    groups,
                ),
                checks=checks,
            )
    yield node(
        "compare-check", home / "matches.json", 10, cmd + " certify", calibration, "cpu"
    )
    for phase, arms in (
        ("mechanism", ("logged", "whole", "local", "outside", "placebo")),
        ("utility", ("base", "solo", "redraw", "shuffle", "both")),
        ("timing", ("first", "later")),
    ):
        previous = ["compare-check"]
        gates = [[prefix + "matches.json", "release"]]
        if phase != "mechanism":
            previous.append("compare-mechanism")
            gates.append([prefix + "mechanism.json", "release"])
        if phase == "timing":
            gates.append([prefix + "matches.json", "later"])
        grades = []
        for b in range(6):
            for arm in arms:
                if b and arm in ("base", "solo"):
                    continue
                for k in families:
                    tag = f"{k}-{b}-{arm}"
                    gpu_task = "fit-" + tag
                    cpu_task = "grade-" + tag
                    folder = home / "runs" / tag
                    yield dict(
                        node(
                            gpu_task,
                            folder / "complete.json",
                            285,
                            f"{cmd} {k} {b} {arm}",
                            previous,
                        ),
                        checks=gates,
                    )
                    yield node(
                        cpu_task,
                        folder / "grades.json",
                        75,
                        f"{report} {k} {b} {arm}",
                        [gpu_task],
                        "cpu",
                    )
                    grades.append(cpu_task)
        yield node(
            "compare-" + phase,
            home / f"{phase}.json",
            40,
            report + " " + phase,
            grades,
            "cpu",
        )
