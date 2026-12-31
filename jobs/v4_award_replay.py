"""Empirical changes of teacher choice. Original screen decisions stay fixed."""


def tasks(node, work, out):
    home = out / "teacher"
    for j in range(4):
        for key in ("math", "q314", "o332", "code"):
            name = f"replay-{key}-{j}"
            deps = (
                [f"replay-{k}-{j}" for k in ("q314", "o332")]
                if key == "code"
                else ["bank-m"]
                if key == "math"
                else ["extra-r1"]
            )
            yield node(
                name,
                home / f"{key}-{j}.json",
                {"math": 30, "code": 23, "q314": 37, "o332": 50}[key],
                f"python3 -m v4.replay_teacher {key} {j}",
                deps,
                "h100" if key == "q314" else "h200",
            )
    for label in ("math", "code"):
        yield node(
            "replay-support-" + label,
            home / f"support-{label}.json",
            12 if label == "math" else 65,
            f"python3 -m v4.replay_stats {label}",
            [f"replay-{label}-{i}" for i in range(4)],
            "cpu",
        )
    other = out / "controls/combinations"
    yield node(
        "combine-fixture",
        other / "fixture.json",
        14,
        "python3 tests/smoke_v4_replay.py",
        device="cpu",
    )
    for stage in ("pilot", "follow"):
        parents = []
        for arm in (
            "live-0",
            "live-1",
            "base",
            "failed-0",
            "failed-1",
            "excluded-0",
            "excluded-1",
        ):
            seeds = (
                (0,)
                if arm == "base"
                else ((259201,) if stage == "pilot" else (259202, 259203, 259204))
            )
            for seed in seeds:
                for key in ("qwen3", "o37"):
                    name = f"{key}-{arm}-{seed}"
                    job = f"combine-{stage}-{name}"
                    parents.append(job)
                    deps = ["combine-fixture"]
                    if seed:
                        deps.append("tab-" + name)
                    if stage == "follow":
                        deps.append("combine-report-pilot")
                    spec = node(
                        job,
                        other / stage / name / "complete.json",
                        16 if stage == "pilot" else 27,
                        f"python3 -m v4.recombine {stage} {key} {arm} {seed}",
                        deps,
                        "h100" if key == "qwen3" else "h200",
                    )
                    if stage == "follow":
                        spec["gate"] = [
                            "runs/v4/award/controls/combinations/pilot.json",
                            "expand",
                        ]
                    yield spec
        yield node(
            "combine-report-" + stage,
            other / f"{stage}.json",
            15,
            f"python3 -m v4.recombine_report {stage}",
            parents,
            "cpu",
        )
    for domain in ("math", "code"):
        yield node(
            "panel-" + domain,
            home / f"panel-{domain}.json",
            12,
            f"python3 -m v4.replay_panel {domain}",
            ["mix-grade-screen-0"],
            "cpu",
        )
    yield node(
        "interim",
        out / "first-pairs.json",
        12,
        "python3 -m v4.award_checkpoint",
        ["combine-fixture"],
        "cpu",
    )
    home = home / "students"
    yield node(
        "transfer-check",
        home / "fixture.json",
        18,
        "python3 -B tests/smoke_v4_replay_student.py",
        [
            "panel-math",
            "panel-code",
            "combine-pilot-qwen3-live-0-259201",
            "combine-pilot-qwen3-live-1-259201",
            "combine-pilot-qwen3-base-0",
        ],
        "cpu",
    )
    for domain in ("math", "code"):
        admit = f"transfer-admit-{domain}"
        yield node(
            admit,
            home / f"{domain}.json",
            30,
            f"python3 -m v4.replay_student admit {domain}",
            ["transfer-check", "replay-support-" + domain],
            "cpu",
        )
        parents = []
        gate = [f"runs/v4/award/teacher/students/{domain}.json", "release"]
        for seed in (261101, 0, 261102, 261103):
            for arm in ("aligned", "crossed") if seed else ("base",):
                for k in ("qwen3", "o37"):
                    name = f"{k}-{arm}-{seed}"
                    key = f"transfer-{domain}-{name}"
                    output = home / domain / name
                    args = f"{domain} {k} {arm} {seed}"
                    minutes = (220 if domain == "math" else 150) if seed else 110
                    yield dict(
                        node(
                            key,
                            output / "complete.json",
                            minutes,
                            f"python3 -m v4.replay_student {args}",
                            [admit],
                            "h200",
                        ),
                        gate=gate,
                    )
                    parents.append(key + "-grade")
                    yield node(
                        key + "-grade",
                        output / "grades.json",
                        35 if domain == "math" else 90,
                        f"python3 -m v4.replay_result {args}",
                        [key],
                        "cpu",
                    )
        yield node(
            f"transfer-report-{domain}",
            home / f"report-{domain}.json",
            22,
            f"python3 -m v4.replay_result report {domain}",
            parents,
            "cpu",
        )
    for k in ("qwen3", "o37"):
        for part, arms in (
            ("core", ("base", "live-0", "live-1")),
            ("controls", ("failed-0", "failed-1", "excluded-0", "excluded-1")),
        ):
            parents = [
                f"combine-pilot-{k}-{a}-" + ("0" if a == "base" else "259201")
                for a in arms
            ]
            yield node(
                f"semantic-{k}-{part}",
                other / f"sensitivity-{k}-{part}.json",
                36,
                f"python3 -m v4.recombine_sensitivity {k} {part}",
                parents,
                "cpu",
            )
    fn = out / "controls/functional"
    yield node(
        "func-setup",
        fn / "setup.json",
        12,
        "python3 -m v4.functional_transfer setup",
        device="cpu",
    )
    final = []
    for seed in (0, 259201, 259202, 259203, 259204):
        for arm in ("live-0", "live-1") if seed else ("base",):
            for k in ("qwen3", "o37"):
                key = f"{k}-{arm}-{seed}"
                job = "func-" + key
                args = f"{k} {arm} {seed}"
                yield node(
                    job,
                    fn / key / "done.json",
                    32,
                    f"python3 -m v4.functional_transfer {args}",
                    ["func-setup"] + (["tab-" + key] if seed else []),
                    "h200" if k == "o37" else "h100",
                )
                final.append(job + "-grade")
                yield node(
                    job + "-grade",
                    fn / key / "grade.json",
                    25,
                    f"python3 -m v4.functional_report {args}",
                    [job],
                    "cpu",
                )
    yield node(
        "func-report",
        fn / "report.json",
        20,
        "python3 -m v4.functional_report report",
        final,
        "cpu",
    )
    labs = out / "teacher/numbering"
    yield node(
        "labels-check",
        labs / "fixture.json",
        13,
        "python3 -B tests/smoke_v4_replay_labels.py",
        ["replay-support-math"],
        "cpu",
    )
    for domain in ("math", "code"):
        parents = []
        for j in range(4):
            name = f"labels-{domain}-{j}"
            parents.append(name)
            yield node(
                name,
                labs / f"{domain}-{j}.json",
                46 if domain == "math" else 26,
                f"python3 -m v4.replay_labels {domain} {j}",
                ["labels-check", "replay-support-" + domain],
                "h200",
            )
        yield node(
            "labels-report-" + domain,
            labs / f"report-{domain}.json",
            18,
            f"python3 -m v4.replay_labels report {domain}",
            parents,
            "cpu",
        )
    for domain in ("math", "code"):
        yield node(
            "cheap-" + domain,
            out / "teacher" / f"cheap-{domain}.json",
            16,
            f"python3 -m v4.replay_baselines {domain}",
            ["panel-" + domain, "replay-support-" + domain],
            "cpu",
        )
    yield node(
        "public-taco",
        out / "teacher/public/summary.json",
        40,
        "python3 -m v4.replay_public",
        ["panel-code"],
        "cpu",
    )
    for d, parent in (("math", "cheap-math"), ("code", "public-taco")):
        yield node(
            "components-check-" + d,
            home / f"check-components-{d}.json",
            14,
            f"python3 -m v4.replay_outcomes {d} check",
            [parent],
            "cpu",
        )
        yield node(
            "components-" + d,
            home / f"components-{d}.json",
            30,
            f"python3 -m v4.replay_outcomes {d}",
            ["components-check-" + d, "transfer-report-" + d],
            "cpu",
        )
