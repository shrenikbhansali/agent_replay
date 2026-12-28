"""Read-only experiment checklist. Print missing Slurm commands without submitting.

A prior failed job may have a separately verified score file. The checklist
shows only commands never attempted. Use jobs/v4_progress.py to check receipts.
"""

import argparse
from collections import defaultdict, Counter
from pathlib import Path
from itertools import product
import csv, shlex
import json
import hashlib

R = ("qwen3", "o37")
AB = ("A", "B")
H = (*AB, "equal", "random")
GS = ("original", "ties", "unique", "both", "set", "uniform")
C = ("base", "verify_base", "first", "last", "crossed", "set", "uniform", "verify")
D = ("bird", "lcb")
ALLOCATION = Path("results/v4/allocation_lock.json")
MATH = Path("results/v4/math_assignment.json")
CAT = defaultdict(list)


def add(group, tag, minutes, program, opts=""):
    cmd = "python3 -m v4." + program
    CAT[group].append((tag, minutes, opts, cmd))


for s, r, a in product(range(140401, 140404), R, H):
    add("dual", f"dual-{r}-{a}-{s}", 27, f"dual {r} {a} --seed {s}")
if Path("results/v4/rewrites/assignments.json").exists():
    for j, task, r in product(range(3), ("uf", "hs"), R):
        seed=(143101 if task=="uf" else 146201)+j
        refroot="order" if task=="uf" else "orientation_trial/complete"
        if not Path(f"runs/v4/{refroot}/{r}/ref/complete.json").is_file():
            continue
        for chain in ("A", "B", "AB", "BA", "ABE", "BAE", "AA", "BB"):
            if len(chain)>1 and not Path(f"runs/v4/rewrites/{r}/{task}/{chain[:-1]}_{seed}/fit.json").is_file():
                continue
            phase = ("one" if j==0 else "replicate") if len(chain)==1 else (
                "common" if len(chain)==3 else "last" if chain in ("AB","BA") else "repeat"
            )
            add("rewrite-"+phase, f"rw-{task}-{r}-{chain}-{seed}",
                99 if task=="uf" else 121, f"rewrites_fit fit {r} {task} {seed} {chain}")


if Path("prereg/v4_sequence.md").exists():
    for j, task, r in product(range(3), ("natural", "votes"), R):
        seed = (143101 if task == "natural" else 145801) + j
        if task == "natural":
            path = Path("runs/v4/order") / r
            starter = [path / f"natural_00{z}_{seed}" for z in "pn"]
        else:
            path = Path("runs/v4/channels") / r
            starter = [path / f"votes_{z}_{seed}" for z in "pm"]
        if not all((folder / "complete.json").is_file() for folder in starter):
            continue
        for seq in ("NP", "PN", "NPE", "PNE", "PE", "NE", "PP", "NN"):
            stage = {"NP":"recent", "PN":"recent", "NPE":"common", "PNE":"common"}.get(seq, "control")
            prior = Path("runs/v4/sequence") / r / task / f"{seq[:2]}_{seed}"
            if stage == "common" and not (prior / "complete.json").is_file():
                continue
            group = "sequence-" + stage
            add(group, f"time-{r}-{seq}-{seed}", 103, f"sequence_fit {r} {task} {seq} {seed}", "--mem 54")
if Path("results/v4/relabel/enrollment.json").exists():
    for model in ("original", "neural", "distil"):
        add("relabel", f"anno-{model}", 66, f"relabel_score {model}", "--mem 44")

for model in ("sq","sl","sn"):
    if Path(f"results/v4/matching/external/data_{model}.json").is_file():
        add("styles", f"sty-{model}", 152, f"style_score {model}", "--mem 56")


if Path("prereg/v4_reward.md").exists():
    for model in ("rm13", "uf13", "rm70", "uf70", "ppo13", "ppouf13", "ppo70", "ppouf70"):
        large = model in ("rm70", "uf70")
        policy = model.startswith("ppo")
        opts = "--mem 74 --gpu h200" if large else "--mem 64"
        block = "reward-policy" if policy else ("reward-large" if large else "reward")
        # Each stage holds only a single verified shard in job-local storage.
        add(block, f"rm-{model}", 186 if large else (76 if policy else 66), f"reward_score {model}", opts)
if Path("prereg/v4_scale_order.md").exists():
    # The larger models require extra memory. Each entry is one GPU.
    scale_times = {
        "q314": (96, 166, "--mem 66"),
        "gr8": (72, 114, "--mem 64"),
        "ms24": (135, 210, "--mem 92 --gpu h200"),
        "phi14": (96, 155, "--mem 68"),
        "o332": (170, 280, "--mem 112 --gpu h200"),
    }
    for r, (ref_time, runtime, op) in scale_times.items():
        sub = Path("runs/v4/order_scale") / r
        if (sub / "data/complete.json").exists():
            add("scale-ref", f"sc-{r}-ref", ref_time, f"scale_fit {r} base", op)
    for s, r, a in product(range(143101, 143104), scale_times, ("released", "reversed", "tie_aware")):
        if not Path(f"runs/v4/order_scale/{r}/ref/numerical.json").exists():
            continue
        _, duration, op = scale_times[r]
        block = "scale-mid" if a == "tie_aware" else "scale-pilot" if s == 143101 else "scale-repeat"
        add(block, f"sc-{r}-{a}-{s}", duration, f"scale_fit {r} {a} {s}", op)

if Path("results/v4/upgrade/enrollment.json").is_file():
    for r in R:
        add("return-base", f"mt-{r}-base", 25, f"upgrade_mt {r} base")
    for k, r in product(range(1, 8), R):
        if all(Path(f"runs/v4/order/{r}/bridge_{k:02d}{j}_143101/fit.json").is_file() for j in "pn"):
            add("return-pair", f"mt-{r}-{k}", 39, f"upgrade_mt {r} {k}p {k}n")

if Path("results/v4/stopping/enrollment.json").is_file():
    for a in ("help", "base", "mean"):
        add("stop-tulu", f"stop-tulu-{a}", 130, f"stopping tulu public {a}", "--mem 76")
    for r in R:
        add("stop-base", f"stop-ref-{r}", 106, f"stopping {r} base base")
    for s, t, r in product(range(146201, 146204), ("full", "short", "balance"), R):
        trial = Path("runs/v4/orientation_trial")
        prefix = trial/r if t == "short" else trial/"complete"/r
        arms = ("min", "higher")
        paths = [prefix/(f"{a}_{s}" if t == "short" else f"{t}_{a}_{s}")/"fit.json" for a in arms]
        if all(p.is_file() for p in paths):
            for a in arms:
                add("stop-" + t, f"stop-{t}-{r}-{a}-{s}", 138, f"stopping {r} {t} {a} {s}")

if Path("results/v4/rb2/enrollment.json").is_file():
    for a in ("base", "help", "prm", "mean", "overall"):
        add("rb2-tulu", "rb-tulu-" + a, 54, f"rb2_score tulu public {a}")
    for r in R:
        add("rb2-base", "rb-ref-" + r, 34, f"rb2_score {r} base base")
    for s, r, (a, label) in product(
        range(143101, 143104), R, (("released", "00p"), ("reversed", "00n"), ("tie_aware", "soft"))
    ):
        if not Path(f"runs/v4/order/{r}/natural_{label}_{s}/fit.json").exists():
            continue
        add("rb2-order", f"rb-order-{r}-{label}-{s}", 40, f"rb2_score {r} order {a} {s}")
    for s, t, r, a in product(range(146201, 146204), ("full", "short", "balance"), R, ("min", "higher")):
        suffix = f"{r}/{a}_{s}" if t == "short" else f"complete/{r}/{t}_{a}_{s}"
        if not Path(f"runs/v4/orientation_trial/{suffix}/fit.json").exists():
            continue
        add("rb2-" + t, f"rb-{t}-{r}-{a}-{s}", 40, f"rb2_score {r} {t} {a} {s}")



if Path("prereg/v4_orientation_trial.md").exists():
    for r in R:
        add("hs-data", f"hs-bank-{r}", 33, f"orientation_bank {r}", "--cpu --cpus 5 --mem 31")
        if Path(f"runs/v4/orientation_trial/{r}/data/complete.json").exists():
            add("hs-base", f"hs-ref-{r}", 53, f"orientation_fit {r}")
    for s, a, r in product(
        range(146201, 146204),
        ("min", "higher", "short", "coin", "fliptie", "split", "weak55", "weak60"),
        R,
    ):
        if Path(f"runs/v4/orientation_trial/{r}/ref/complete.json").exists():
            group = (
                "hs-main"
                if a in ("min", "higher")
                else "hs-control"
                if a in ("short", "coin")
                else "hs-dose"
            )
            add(group, f"hs-{r}-{a}-{s}", 102, f"orientation_fit {r} {a} {s}")


if Path("results/v4/orientation_trial/complete/enrollment.json").exists():
    for r in R:
        add("long-base", f"ct-ref-{r}", 68, f"context_fit {r}")
    for seed, kind, r, a in product(
        range(146201, 146204), ("full", "balance", "rescore"), R, ("min", "higher")
    ):
        if not Path(f"runs/v4/orientation_trial/complete/{r}/ref/complete.json").exists():
            continue
        if (
            kind == "rescore"
            and not Path(f"runs/v4/orientation_trial/{r}/{a}_{seed}/fit.json").exists()
        ):
            continue
        add(
            "long-" + kind,
            f"ct-{kind}-{r}-{a}-{seed}",
            70 if kind == "rescore" else 151,
            f"context_fit {r} {kind} {a} {seed}",
        )


if Path("results/v4/incidence/enrollment.json").is_file():
    for j,r in product(range(1,4),R):
        if j==1:
            add("reuse", f"reuse-{r}-ref", 41, f"incidence_score {r} ref 0")
        for arm,prefix in (("natural",f"order/{r}/natural_00p_{143100+j}"),
                           ("h4",f"channels/{r}/h4_pp_{145800+j}"),
                           ("votes",f"channels/{r}/votes_p_{145800+j}")):
            if Path(f"runs/v4/{prefix}/fit.json").is_file():
                group="reuse" if j==1 else "reuse-rep"
                add(group, f"reuse-{r}-{arm}-{j}", 49, f"incidence_score {r} {arm} {j}")

for task,r in product(("uf","hs"),R):
    if Path(f"results/v4/fallback/{task}/enrollment.json").exists():
        add("fall-base", f"fall-{task}-{r}-base", 23, f"fallback_fit {task} {r}")

for seed,arms,task,r in product(range(149101,149104), (("x","y"),("stopx","stopy"),("list","winner")), ("uf","hs"), R):
    if not Path(f"runs/v4/fallback/{task}/{r}/ref/complete.json").is_file():
        continue
    for arm in arms:
        group = ("fall-pilot" if seed==149101 else "fall-main") if arm in ("x","y") else ("fall-stop" if arm.startswith("stop") else "fall-"+arm)
        add(group,f"fall-{task}-{r}-{arm}-{seed}",65,
            f"fallback_fit {task} {r} {arm} {seed}")

for seed, task, r in product(range(149101,149104), ("uf","hs"), R):
    if Path(f"runs/v4/fallback/{task}/{r}/ref/complete.json").is_file():
        group="couple-pilot" if seed==149101 else "couple-main"
        add(group, f"couple-{task}-{r}-{seed}", 128, f"coupling_fit {task} {r} {seed}")

for seed, task, r in product(range(149301,149304), ("uf","hs"), R):
    if not Path(f"runs/v4/fallback/{task}/{r}/ref/complete.json").is_file():
        continue
    if Path(f"results/v4/pairing/{task}/design.json").is_file():
        group="pairs-pilot" if seed==149301 else "pairs-main"
        for arm in ("x","y"):
            add(group,f"pairs-{task}-{r}-{arm}-{seed}",32,
                f"pairing_fit {task} {r} {arm} {seed}")

if Path("results/v4/one_file/enrollment.json").is_file():
    for name in ("mean", "overall", "base", "prm"):
        group = "one-file" if name != "prm" else "one-prm"
        add(group, f"one-{name}", 126, f"one_file {name}", "--cpus 6 --mem 99")

if Path("results/v4/runner/enrollment.json").is_file():
    for name in ("mean", "overall", "base"):
        add("runner", f"runner-{name}", 44, f"runner {name}", "--cpus 6 --mem 99")

if Path("results/v4/rubric/enrollment.json").is_file():
    for name in ("mean", "overall", "base"):
        add("rubric", f"rub-{name}", 102, f"rubric {name}", "--cpus 6 --mem 99")


if Path("results/v4/fourway/enrollment.json").is_file():
    for name in ("mean", "overall", "base"):
        add("fourway", f"fw-{name}", 110, f"fourway {name}", "--cpus 6 --mem 99")


if Path("prereg/v4_precision.md").exists():
    for name in ("base", "help", "mean", "overall", "prm", "hh", "arena23", "arena24"):
        extra = name in ("hh", "arena23", "arena24")
        add(
            "fine-extra" if extra else "fine",
            f"fine-{name}",
            90 if extra else 118,
            f"fine_score {name}",
            "--cpus 6 --mem 98",
        )


if Path("results/v4/sibling/enrollment.json").exists():
    for name in ("mean", "overall", "base", "prm", "help"):
        add("sibling", f"sib-{name}", 80, f"sibling_score {name}", "--cpus 6 --mem 98")


if Path("prereg/v4_direct_public.md").exists():
    add("tulu-inputs", "tl-pack", 32, "tulu_data --threads 4", "--cpu --cpus 4 --mem 20")
    if Path("results/v4/public_orientation/enrollment.json").is_file():
        for name in ("base", "help", "prm", "mean", "overall", "arena23", "arena24", "hh"):
            add(
                "tulu-main" if name in ("base", "help") else "tulu-control",
                f"tl-{name}",
                110,
                f"tulu_score {name}",
                "--cpus 6 --mem 98",
            )

if Path("results/v4/hidden/external_lock.json").is_file():
    add("implicit", "imp-base", 38, "uf_score run zs_base 0")
    for s, a in product(range(131601, 131604), ("released", "reversed", "random", "tie_aware")):
        group = "implicit" if a in ("released", "reversed") else "implicit-control"
        add(group, f"imp-{a}-{s}", 38, f"uf_score run {a} {s}")
if Path("results/v4/channels/enrollment.json").is_file():
    for r in R:
        add("channel-inputs", f"ch-pack-{r}", 36, f"channel_bank {r}", "--cpu --cpus 4 --mem 28")
        if Path(f"runs/v4/channels/{r}/data/complete.json").is_file():
            add("channel-base", f"ch-ref-{r}", 74, f"channel_fit {r}")
    for trial, task, arm, reader in product(
        range(145801, 145804), ("h4", "votes"), ("pp", "pm", "mp", "mm", "zz"), R
    ):
        if not Path(f"runs/v4/channels/{reader}/ref/complete.json").is_file():
            continue
        if task == "votes":
            if arm in ("mp", "mm"):
                continue
            arm = {"pp": "p", "pm": "m", "zz": "z"}[arm]
        group = (
            "channel-soft"
            if arm.startswith("z")
            else "channel-factorial"
            if arm in ("mp", "mm")
            else "channel"
        )
        add(
            group,
            f"ch-{reader}-{task}-{arm}-{trial}",
            105,
            f"channel_fit {reader} {task} {arm} {trial}",
        )
if Path("results/v4/history/negative_panel.json").is_file():
    for a in ("zs_base", "zd_released"):
        add("negative", f"neg-{a}", 48, f"negative_score {a} 0")
    for s, a in product(range(131601, 131604), ("released", "reversed", "random", "tie_aware")):
        group = "negative" if a == "released" else "negative-control"
        add(group, f"neg-{a}-{s}", 48, f"negative_score {a} {s}")
if Path("results/v4/hidden/generation_lock.json").is_file():
    for seed, arm in product(range(131601, 131604), ("released", "reversed", "tie_aware", "random")):
        group = "write-archive" if arm in ("released", "reversed") else "write-control"
        add(group, f"write-{arm}-{seed}", 89, f"uf_free zs {arm} {seed}")
    for seed, r, arm in product(range(143101, 143104), R, ("released", "reversed", "tie_aware")):
        label = {"released": "00p", "reversed": "00n", "tie_aware": "soft"}[arm]
        if Path(f"runs/v4/order/{r}/natural_{label}_{seed}/fit.json").is_file():
            add("write-modern", f"write-{r}-{arm}-{seed}", 89, f"uf_free {r} {arm} {seed}")
    for k, r, letter in product(range(1, 8), R, ("p", "n")):
        if Path(f"runs/v4/order/{r}/bridge_{k:02d}{letter}_143101/fit.json").is_file():
            add("write-bridge", f"write-{r}-{k}{letter}", 89, f"uf_free {r} {k}{letter} 143101")
if Path("results/v4/order/enrollment.json").is_file():
    for r in R:
        add("order-inputs", f"od-pack-{r}", 24, f"uf_bank {r}", "--cpu --cpus 4 --mem 24")
        if Path(f"runs/v4/order/{r}/data/complete.json").is_file():
            add("order-base", f"od-base-{r}", 71, f"uf_dpo reference {r}")
    for seed, r, sign in product(range(143101, 143104), R, (1, -1, 0)):
        if not Path(f"runs/v4/order/{r}/ref/complete.json").is_file():
            continue
        suffix = {1: "P", -1: "N", 0: "U"}[sign]
        rule = 0 if sign else "soft"
        add(
            "order-natural",
            f"od-nt-{r}-{suffix}-{seed}",
            104,
            f"uf_dpo fit {r} natural {rule} {sign or 1} {seed}",
        )
    for seed, r, sign in product(range(143101, 143104), R, (1, -1)):
        label = "p" if sign == 1 else "n"
        if Path(f"runs/v4/order/{r}/ref/complete.json").is_file():
            add(
                "order-end",
                f"od-end-{r}-{label}-{seed}",
                104,
                f"uf_dpo fit {r} natural 21 {sign} {seed}",
            )
        if Path(f"runs/v4/order/{r}/natural_21{label}_{seed}/fit.json").is_file():
            add("write-end", f"wr-end-{r}-{label}-{seed}", 89, f"uf_free {r} end{label} {seed}")
    for rule, r, sign in product(range(11), R, (1, -1)):
        if not Path(f"runs/v4/order/{r}/ref/complete.json").is_file():
            continue
        if rule == 0 and sign == -1:
            continue
        if rule > 7 and not Path(f"results/v4/order/{r}/forecast.json").is_file():
            continue
        group = "order-unseen" if rule > 7 else ("order-neutral" if not rule else "order-bridge")
        label = f"{rule}{'P' if sign==1 else 'N'}" if rule else "soft"
        add(group, f"od-br-{r}-{label}", 104, f"uf_dpo fit {r} bridge {rule or 'soft'} {sign} 143101")
if Path("results/v4/opposition/enrollment.json").is_file():
    sizes = {
        "o37": (34, 34, ""), "qwen3": (34, 34, ""),
        "q314": (38, 45, "--mem 70"), "ms24": (49, 40, "--mem 90 --gpu h200"),
        "o332": (80, 78, "--mem 105 --gpu h200"),
    }
    for seed, arm, r, mode in product(range(142701, 142704), ("oppF", "oppL", "allF", "allL", "forkF", "forkL"), sizes, ("sql", "python")):
        if r in R and not arm.startswith("opp"):
            continue
        group = "opp" if r in R else ("opp-fork" if arm.startswith("fork") else "opp-" + r)
        group += "-pilot" if seed == 142701 else "-rep"
        small, large, opts = sizes[r]
        add(group, f"op-{mode}-{r}-{arm}-{seed}", small if mode == "sql" else large,
            f"opposition run {mode} {r} {arm} {seed}", opts)


if Path("prereg/v4_blind_probe.md").is_file():
    for r in R:
        if all(Path(f"runs/v4/order/{r}/natural_00{v}_143101/fit.json").is_file() for v in "pn"):
            add("blind-order", f"blind-ord-{r}-1", 19, f"blind_probe {r} order --seeds 143101")


if Path("results/v4/single_pass/enrollment").is_dir():
    for seed, arm, r, mode in product(
        range(152101, 152104),
        ("F", "SF", "L", "SL", "Lottery", "RF", "RL", "DF", "DL", "NF", "NL", "MildF", "MildL"),
        R, ("sql", "python"),
    ):
        if not Path(f"results/v4/single_pass/enrollment/{mode}_{r}_{seed}.json").is_file():
            continue
        g = "mild" if arm.startswith("Mild") else "response" if arm in ("RF", "RL") else (
            "delete" if arm.startswith(("D", "N")) else "primary"
        )
        group = f"single-{g}" + ("-pilot" if seed == 152101 else "-main")
        add(group, f"sp-{mode}-{r}-{arm}-{seed}", 48 if mode == "sql" else 44,
            f"single_pass run {mode} {r} {arm} {seed}")


for condition in ("repeat","instruction"):
    for name,minutes in (("gr8",57),("o37",54),("qwen3",55),("q314",73),("ms24",115),("o332",129)):
        if Path(f"results/v4/matching/swap/repeat/inputs/{name}.json").exists():
            opt="--cpus 6 --mem 96 --gpu h200" if name=="o332" else "--cpus 6 --mem 72"
            add("judge-"+condition, f"jp-{name}-{condition}", minutes, f"repeat_score run {name} {condition}", opt)

if Path("results/v4/heading_tree/enrolled").is_dir():
    for number, treatment, hand, who, task in product(
        range(3), ("Whole","P9","P15","P12","At","Away"),"FL", R, ("sql","python")
    ):
        arm=treatment+hand
        seed=(160801 if treatment.startswith("P") else 155101)+number
        parent="minority" if treatment.startswith("P") else "heading"
        mark=f"{task}_{who}_{arm}_{seed}"
        if not Path(f"results/v4/heading_tree/enrolled/{task}_{who}.json").exists():
            continue
        if not Path(f"runs/v4/{parent}/{mark}/complete.json").is_file():
            continue
        group="tree-"+treatment.lower()+("-main" if number else "-pilot")
        add(group, f"tree-{task}-{who}-{arm}-{seed}", 34 if task=="sql" else 29,
            f"tree_score run {task} {who} {arm} {seed}")

if Path("results/v4/matching/swap/committee/inputs").is_dir():
    for task,name in product(("gpqa","ifeval"),("phi14","gemma412")):
        file=Path(f"results/v4/matching/swap/committee/inputs/{name}.json")
        if not file.exists():
            continue
        z=json.loads(file.read_text())["tables"][task]
        minutes=20+int(z["total_tokens"]/(205000 if name=="phi14" else 170000))
        add("committee-"+task, f"cmt-{name}-{task}",minutes,
            f"committee_gemma run {task}" if name=="gemma412" else f"committee_score run {name} {task}",
            "--cpus 6 --mem 78 --gpu h200")



if Path("results/v4/matching/swap/enrolled").is_dir():
    tasks = ("gpqa", "rmb", "ifeval", "mbpp_plus", "math", "mmlu_pro")
    for t, name in product(tasks, ("gr8","o37","qwen3","q314","ms24","o332","q257")):
        reg = Path(f"results/v4/matching/swap/enrolled/{name}.json")
        if not reg.exists():
            continue
        z = json.loads(reg.read_text())["tables"][t]
        divisor={"gr8":450000,"o37":450000,"qwen3":460000,"q314":330000,"ms24":230000,"o332":175000,"q257":440000}[name]
        minutes = 20+int(z["total_tokens"]/divisor)
        opt = "--cpus 6 --mem 96 --gpu h200" if name=="o332" else "--cpus 6 --mem 72"
        add("judge-"+name, f"judge-{name}-{t}", minutes, f"swap_score run {name} {t}", opt)




if Path("prereg/v4_scale_controls.md").is_file():
    for mode,r,arm in product(("python","sql"),("ms24","q314","o332"),("base","sym")):
        opts="--gpu h200 --mem 86" if r=="o332" else "--mem 68"
        name="scale-control-"+r
        add(name,f"scale-{mode}-{r}-{arm}",(91 if r=="o332" else 72) if arm=="sym" else 55,
            f"scale_controls run {mode} {r} {arm}",opts)




for s, mode, side, r, mode_table in product(
    range(161901,161904), ("python","sql"), "FL", R, "MP"
):
    arm = mode_table+side
    if not Path(f"results/v4/fixed_mode/enrolled/{mode}_{r}_{s}.json").is_file():
        continue
    group = "mode-like-" + ("pilot" if s==161901 else "main")
    add(group,f"mlk-{mode}-{r}-{arm}-{s}",77 if mode=="sql" else 44,
        f"mode_likelihood {mode} {r} {arm} {s}", "--mem 58")

if Path("results/v4/fixed_mode/enrolled").is_dir():
    for s,mode,r,side,t in product(range(161901,161904),("python","sql"),R,"FL","MP"):
        arm=t+side
        if not Path(f"results/v4/fixed_mode/enrolled/{mode}_{r}_{s}.json").is_file():
            continue
        group="mode-"+("pilot" if s==161901 else "main")
        add(group,f"mode-{mode}-{r}-{arm}-{s}",79 if mode=="sql" else 89,
            f"mode_run run {mode} {r} {arm} {s}")



if Path("results/v4/minority/enrolled").is_dir():
    for s,p,side,mode,r in product(range(160801,160804),(9,15,12),"FL",("sql","python"),R):
        arm=f"P{p}{side}"
        if not Path(f"results/v4/minority/enrolled/{mode}_{r}_{s}.json").is_file():
            continue
        group="mi-"+("end" if p!=12 else "center")+("-pilot" if s==160801 else "-main")
        add(group,f"mi-{mode}-{r}-{arm}-{s}",57 if mode=="sql" else 63,
            f"minority_run run {mode} {r} {arm} {s}")

if Path("results/v4/heading/enrolled").is_dir():
    for s,part,mode,side,r in product(range(155101,155104),("Whole","At","Away","Neutral"),("python","sql"),"FL",R):
        if part=="Neutral" and side=="L":
            continue
        arm=part+side if part!="Neutral" else part
        if not Path(f"results/v4/heading/enrolled/{mode}_{r}_{s}.json").is_file():
            continue
        group="head-"+part.lower()+("-pilot" if s==155101 else "-main")
        add(group,f"hd-{mode}-{r}-{arm}-{s}",54 if mode=="sql" else 58,
            f"heading_run run {mode} {r} {arm} {s}")




if Path("results/v4/decode_exchange/enrolled").is_dir():
    for s, arm, r, mode in product(range(142701,142704),
                                   ("oppF","oppL","forkF","forkL","sym","base"),R,("python","sql")):
        if arm=="base" and s!=142701:
            continue
        if not Path(f"results/v4/decode_exchange/enrolled/{mode}_{r}.json").is_file():
            continue
        u="opp" if arm.startswith("opp") else "fork" if arm.startswith("fork") else "control"
        group=f"dx-{u}" + ("-pilot" if s==142701 else "-main")
        add(group, f"dx2-{mode}-{r}-{arm}-{s}",57 if mode=="python" else 58,
            f"decode_exchange run {mode} {r} {arm} {s}")


if Path("results/v4/evalplus/checked.json").is_file():
    for who,mins in [("ms24",52),("gr8",34),("q314",44),("o332",69),("gemma412",55),("phi14",46)]:
        phase="fresh" if who in ("gr8","ms24") else "large" if who in ("q314","o332") else "extra"
        mem=84 if who in ("ms24","o332","gemma412") else 55
        add("ep-"+phase,f"ep-gen-{who}",mins,f"plus_generate run {who}",f"--mem {mem} --cpus 6")

if Path("results/v4/evalplus/checked.json").is_file():
    directory = Path("results/v4/evalplus/proposers")
    for panel,pair in [("fresh",("ms24","gr8")),("large",("o332","q314")),("extra",("gemma412","phi14"))]:
        if not all((directory/(k+".json")).exists() for k in pair):
            continue
        for off,a,r in product(range(3),("forkF","forkL","oppF","oppL","nextF","nextL","sym","base","allF","allL",
                                        "WholeF","WholeL","AtF","AtL","AwayF","AwayL","Neutral"),R):
            if a=="base" and off:
                continue
            hd=a[0].isupper()
            s=(155101 if hd else 142701)+off
            key = a[:-1].lower() if a.endswith(("F","L")) else ("neutral" if hd else "control")
            kind="heading" if hd else "opposition" if a.startswith("opp") else "token"
            if a!="base" and not Path(f"runs/v4/{kind}/python_{r}_{a}_{s}/checked.json").is_file():
                continue
            phase="main" if off else "pilot"
            minutes=45 if hd or panel=="fresh" else 29
            add(f"ep-{panel}-{key}-{phase}",f"ef-{panel}-{r}-{a}-{s}",minutes,f"plus_writer run {panel} {r} {a} {s}","--mem 54")

if Path("results/v4/two_orders/enrolled").is_dir():
    for panel,off,a,mode,r in product(("primary","transfer"),range(3),("oppF","oppL","base","sym","F","L","Lottery"),("python","sql"),R):
        if (off and a=="base") or not Path(f"results/v4/two_orders/enrolled/{panel}_{mode}_{r}.json").is_file():
            continue
        step = "opp" if a.startswith("opp") else "control" if a in ("sym","base") else "log"
        s = (152101 if step=="log" else 142701)+off
        group = f"two-{panel}-{step}" + ("-pilot" if off==0 else "-main")
        m = (24 if mode=="sql" else 14) + (0 if a=="base" else 18)
        add(group,f"tw-{panel[0]}-{mode}-{r}-{a}-{s}",m,f"two_run run {mode} {r} {a} {s} {panel}", "--mem 56")

if Path("paper/branch/lists.zip").is_file():
    for seed_number, arm, reader in product(range(162101, 162104), ("Restore","Whole","Shared"), R):
        if not Path(f"results/v4/wild_factorial/enrolled/{reader}_{seed_number}.json").is_file():
            continue
        group = "wf-" + ("share" if arm == "Shared" else "restore")
        add(group, f"wf-{reader}-{arm}-{seed_number}", 235 if reader=="qwen3" else 206,
            f"history_run run {reader} {arm} {seed_number}", "--gpu h200 --cpus 6 --mem 68")




if Path("results/v4/wild/enrolled").is_dir():
    for s, arm, reader in product(
        range(162101, 162104), ("Logged", "Draw", "Early", "Late", "base"), R
    ):
        if arm == "base" and s != 162101:
            continue
        if not Path(f"results/v4/wild/enrolled/{reader}_{s}.json").is_file():
            continue
        group = "wild-" + ("log" if arm in ("Logged", "Draw") else "early")
        group = "wild-base" if arm == "base" else group + ("-pilot" if s == 162101 else "-main")
        add(group, f"wild-{reader}-{arm}-{s}", 237 if arm == "base" else 276,
            f"wild_run run {reader} {arm} {s}", "--gpu h200 --cpus 6 --mem 68")

if Path("results/v4/derivations/enrolled").is_dir():
    for s, arm, reader in product(range(154401,154404),("Early","Late","Logged","Draw","base"),R):
        if arm=="base" and s!=154401:
            continue
        if not Path(f"results/v4/derivations/enrolled/{reader}_{s}.json").is_file():
            continue
        group="der-base" if arm=="base" else "der-" + ("early" if arm in ("Early","Late") else "log")
        if arm!="base":
            group += "-pilot" if s==154401 else "-main"
        add(group,f"der-{reader}-{arm}-{s}",174 if arm=="base" else 211,
            f"derivation_run run {reader} {arm} {s}","--gpu h200 --cpus 6 --mem 66")


if Path("results/v4/prefix_link/enrolled").is_dir():
    for s, a, r, m in product(range(153301,153304),
        ("F4","F8","L4","L8","F6","L6","F5","L5","F7","L7"), R, ("sql","python")):
        if not Path(f"results/v4/prefix_link/enrolled/{m}_{r}_{s}.json").is_file():
            continue
        group = "link-" + ("core" if a[-1] in "48" else "mid") + ("-pilot" if s == 153301 else "-rep")
        add(group, f"link-{m}-{r}-{a}-{s}", 44 if m=="sql" else 47,
            f"prefix_link run {m} {r} {a} {s}")




if Path("results/v4/token/enrollment.json").is_file():
    for s, arm, r in product(
        range(142701, 142704),
        ("forkF", "forkL", "allF", "allL", "tailF", "tailL", "sym", "nextF", "nextL"),
        R,
    ):
        for mode in ("sql", "python"):
            if mode == "python" and not all(
                (Path("runs/v4/apps") / m / "checked.json").exists() for m in ("o37", "phi14")
            ):
                continue
            suffix = (
                ""
                if arm.startswith(("fork", "all"))
                else ("-next" if arm.startswith("next") else "-control")
            )
            add(
                "token-" + mode + suffix,
                f"tk-{mode}-{r}-{arm}-{s}",
                34 if mode == "sql" else 32,
                f"token_design run {mode} {r} {arm} {s}",
            )
if Path("prereg/v4_weight_transfer.md").is_file():
    for rep, t, r in product((1, 2, 3), ("lcb", "bird"), R):
        add("weight", f"wt-{t}-{r}-{rep}", 32 if t == "lcb" else 52, f"weight_response {t} {r} {rep}")
if Path("results/v4/parity/enrollment.json").exists():
    for seed, a, t, r in product(range(140201, 140204), AB, ("bird", "spider"), R):
        add(
            "parity",
            f"p-{t}-{r}-{a}-{seed}",
            75 if t == "bird" else 52,
            f"parity format {t} {r} {a} {seed}",
        )
    for seed, a, r in product(range(141101, 141104), H, R):
        add("joint", f"j-{r}-{a}-{seed}", 54, f"parity joint both {r} {a} {seed}")
if Path("results/v4/crossover_lock.json").exists():
    ready = all((Path("runs/v4/apps") / m / "checked.json").exists() for m in ("o37", "o332", "phi14"))
    for rep, a, r in product((1, 2, 3), ("first", "last", "equal", "base"), R):
        if rep > 1 and a == "base":
            continue
        for mode in ("sql", "python"):
            if mode == "python" and not ready:
                continue
            group = "solo" if mode == "sql" else "apps-writers"
            control = "-control" if a in ("base", "equal") else ""
            add(
                group + control,
                f"xo-{mode}-{r}-{a}-{rep}",
                32 if mode == "sql" else 116,
                f"crossover generate {mode} {r} {a} {rep}",
            )
            if not control:
                starts = [
                    Path("runs/v4/crossover/write") / f"{mode}_{r}_{history}_{rep}" / "complete.json"
                    for history in ("first", "last")
                ]
                if all(f.is_file() for f in starts):
                    add(
                        "revision-" + mode,
                        f"rev-{mode}-{r}-{a}-{rep}",
                        76 if mode == "sql" else 95,
                        f"revision run {mode} {r} {a} {rep}",
                    )
                add(
                    "verify-" + mode,
                    f"xo-ver-{mode}-{r}-{a}-{rep}",
                    50 if mode == "sql" else 28,
                    f"crossover probe {mode} {r} {a} {rep}",
                )
for s, t, a, r in product(range(140202, 140204), ("tab",), AB, R):
    add("tab-pair", f"pair-{t}-{r}-{a}-{s}", 17, f"paired {t} {r} {a} --seed {s}")
for s, a, r in product(range(140102, 140104), GS, R):
    add("public", f"gs-{r}-{a}-{s}", 97, f"public {r} {a} --seed {s}")
for q, a, t, r in product([3, 2, 1], ["first", "last"], ("bird", "tab"), R):
    policy = a if t == "bird" else a + "_stress"
    add(
        "swaps",
        f"sub-{t}-{r}-{a}-{q}",
        126 if t == "bird" else 88,
        f"replace run {t} {r} {policy} {q} 0",
    )
for t, arms in [
    ("bird", ("base", "equal")),
    ("tab", ("base", "logged_real", "m1_redraw_real", "logged_cap", "m1_redraw_cap")),
]:
    for q, a, r in product([1, 2, 3], arms, R):
        if a == "base" and q != 1:
            continue
        add(
            "robust",
            f"sub-{t}-{r}-{a}-{q}",
            127 if t == "bird" else 94,
            f"replace run {t} {r} {a} {q} 0",
        )
for q, a, r in product([1, 2, 3], ("first", "last", "base", "equal"), R):
    if a == "base" and q != 1:
        continue
    add("transport", f"sql-{r}-{a}-{q}", 86, f"sql_runs generate {r} {a} {q}")
for a, t, r in product(C, D, R):
    minutes = (52 if a == "verify" else 33) if t == "bird" else (33 if a == "verify" else 24)
    if a == "verify_base":
        minutes = 18
    add("competition", f"comp-{t}-{r}-{a}", minutes, f"competition {t} {r} {a}")
for m in ("gr8", "ms24", "o37"):
    add("apps", f"apps-{m}", 78 if m == "ms24" else 60, f"apps_generate run {m}")
# Probe the ordinal response label and physical position independently.
for a, r in product(
    ("posA", "posB", "oldA", "oldB", "neutral", "idA", "idB", "oldequal", "oldrandom", "base"), R
):
    mins = 20 if a.startswith("old") else 31 if a == "base" else 55
    add("bindings", f"bind-{r}-{a}", mins, f"bindings {r} {a}")
for m in ("qwen3", "phi14", "o332"):
    add("apps-wide", f"apps-{m}", 96 if m == "o332" else 65, f"apps_generate run {m}")
for s in (140602, 140603):
    for t in D:
        add(
            "replicate",
            f"comp-{t}-qwen3-set-{s}",
            47 if t == "bird" else 29,
            f"competition {t} qwen3 set --seed {s}",
        )
for t, a in product(D, ("base", "set", "first", "last", "verify")):
    add(
        "larger",
        f"comp-{t}-q314-{a}",
        90 if t == "bird" else 60,
        f"competition {t} q314 {a}",
        "--gpu h200",
    )
for s in (140601, 140602, 140603):
    series = (
        product(("set", "base", "verify", "first", "last"), (*R, "q314"))
        if s == 140601
        else [("set", "qwen3")]
    )
    for arm, r in series:
        for target in ("spider", "public_bird", "apps"):
            t = "lcb" if target == "apps" else "bird"
            if t == "bird":
                if not all(
                    (Path("runs/v4/published") / m / "checked.json").exists()
                    for m in ("ms24", "gr8", "phi14")
                ):
                    continue
            else:
                if not all(
                    (Path("runs/v4/apps") / m / "checked.json").exists()
                    for m in ("ms24", "gr8", "o37", "phi14", "qwen3", "o332")
                ):
                    continue
            if not (
                Path("runs/v4/competition/screen") / f"{t}_{r}_{arm}_{s}" / "complete.json"
            ).exists():
                continue
            m = {"spider": 37, "public_bird": 58, "apps": 39}[target]
            if r == "q314":
                m += 24
            if arm == "verify":
                m = m * 2 // 3
            add(
                "four-transfer",
                f"x4-{target}-{r}-{arm}-{s}",
                m,
                f"four_transfer {target} {r} {arm} --seed {s}",
            )

for phase, policies in [
    ("dose", ("p6", "m6", "p28", "m28")),
    ("history", ("ABE", "BAE", "EEE", "AAE", "BBE")),
]:
    for a, r in product(policies, R):
        add(phase, f"seq-{r}-{a}", 36 if phase == "dose" else 66, f"history {r} {a}")
if MATH.exists():
    for a, r in product(("base", *GS), R):
        root = Path("runs/v4/gs") / ("clean" if a == "base" else "pilot") / f"{r}_{a}_140101"
        if any((root / (name + ".json")).exists() for name in ("recovered", "complete")):
            add("math", f"mt-{r}-{a}", 56, f"math_transfer {r} {a}")
            if Path("results/v4/gs/census.json").exists():
                add("gs-new", f"gs-repair-{r}-{a}", 38, f"gs_intervene run {r} {a}")
for s, a, r in product(range(140102, 140105), ("original", "move", "change", "swapboth"), R):
    if a != "original":
        add("exchange", f"ex-{r}-{a}-{s}", 100, f"pass_exchange {r} {a} --seed {s}")
    elif s == 140104:
        add("exchange", f"ex-{r}-{a}-{s}", 100, f"public {r} {a} --seed {s}")
    root = Path("runs/v4/gs/pilot") / f"{r}_{a}_{s}"
    if (root / "complete.json").exists():
        if MATH.exists():
            add("exchange-math", f"xm-{r}-{a}-{s}", 56, f"math_transfer {r} {a} --seed {s}")
        if Path("results/v4/gs/census.json").exists():
            add("exchange-extra", f"xe-{r}-{a}-{s}", 38, f"gs_intervene run {r} {a} --seed {s}")
if ALLOCATION.exists():
    digest = hashlib.sha256(ALLOCATION.read_bytes()).hexdigest()
    ready = all(
        (Path("runs/v4") / k / m / "checked.json").exists()
        for k, M in [("apps", ["gr8", "ms24", "o37"]), ("published", ["gr8", "ms24"])]
        for m in M
    )
    for mode in ("transfer", "source"):
        if mode == "transfer" and not ready:
            continue
        for j, a, r in product(range(140401, 140404), H, R):
            add(
                mode,
                f"alloc-{mode}-{r}-{a}-{j}",
                30 if mode == "transfer" else 22,
                f"crosswork {mode} {r} {a} {j} {digest}",
            )


for mode in ("sql", "python"):
    if mode == "python" and not all(
        (Path("runs/v4/apps") / m / "checked.json").exists() for m in ("o37", "phi14")
    ):
        continue
    for seed, r, a in product(range(141201, 141204), (*R, "q314"), ("N0", "N1", "Front", "base")):
        if a == "base" and seed != 141201:
            continue
        group = "names-" + mode
        if r == "q314":
            group += "-scale"
        if a in ("base", "Front"):
            group += "-control"
        mins = (96 if r == "q314" else 76) if mode == "sql" else (125 if r == "q314" else 96)
        add(
            group,
            f"name-{mode}-{r}-{a}-{seed}",
            mins,
            f"name_run run {mode} {r} {a} {seed}",
            "--gpu h200" if r == "q314" else "",
        )


# Three core files and a separate five-choice grid use the same loaded model.
for r,minutes in [
    ("qwen3",82),("o37",98),("q314",119),("o332",182),("ms24",229),
    ("gr8",105),("phi14",118),("gemma412",178),("q257",120),("q2514",154),
]:
    enrollment = Path("results/v4/answer_order/inputs")
    if all((enrollment / f"{r}_{p}.json").is_file() for p in ("core","common")):
        tag="ao-main" if r in ("qwen3","o37","q314","o332","ms24","gr8") else "ao-scale"
        add(tag, f"ao-{r}", minutes, f"{'order_gemma' if r=='gemma412' else 'order_score'} run {r} core common",
            "--mem 80" + (" --gpu h200" if r=="o332" else ""))

    transfer = Path("results/v4/answer_retest/inputs")
    if all((transfer / f"{r}_{p}.json").is_file() for p in ("core","common")):
        plan = Path("prereg/v4_blind_transfer.md")
        assert hashlib.sha256(plan.read_bytes()).hexdigest()=="236500b38a2e747508801b32c446562f23f83628db87f4a1f58de85fddefd359"
        retest = "ax-main" if r in ("qwen3","o37","q314","o332","ms24","gr8") else "ax-extra"
        add(retest, f"ax-retest-{r}", minutes, f"order_replication run {r} core common",
            "--mem 80" + (" --gpu h200" if r=="o332" else ""))


# Extra coverage depends on the time/throughput decision made before grading.
decision = Path("prereg/v4_answer_order_complete.md")
if decision.is_file():
    assert hashlib.sha256(decision.read_bytes()).hexdigest()=="5b6c186d19faf0dd7b69d03e5fe5c8fc7a6e4f78659aff55294752f8a5f6a04a"
    for r,minutes in [
        ("qwen3",118), ("o37",133), ("q314",164), ("o332",239), ("ms24",222),
        ("gr8",151), ("phi14",174), ("gemma412",239), ("q257",141), ("q2514",191),
    ]:
        enrollment = Path("results/v4/answer_order/inputs")
        if all((enrollment / f"{r}_rest{p}.json").is_file() for p in range(4)):
            tag = "ao-rest" if r in ("qwen3","o37","q314","o332","ms24","gr8") else "ao-stretch"
            blocks = ("rest0 rest1", "rest2 rest3") if r in ("ms24","o332","gemma412") else ("rest0 rest1 rest2 rest3",)
            for j,part in enumerate(blocks):
                limit = minutes if len(blocks)==1 else 195 if r=="ms24" else 164
                add(tag, f"ao-rest{j}-{r}", limit,
                    f"{'order_gemma' if r=='gemma412' else 'order_score'} run {r} {part}",
                    "--mem 80" + (" --gpu h200" if r=="o332" else ""))


def normalize(cmd):
    lst = shlex.split(cmd)
    if len(lst) > 2:
        d = {
            "v4.public": "140101",
            "v4.dual": "140401",
            "v4.competition": "140601",
            "v4.bindings": "140401",
            "v4.history": "140401",
            "v4.four_transfer": "140601",
            "v4.math_transfer": "140101",
        }.get(lst[2])
        if d and "--seed" not in lst:
            lst += ["--seed", d]
    return tuple(lst)


def checklist():
    p = argparse.ArgumentParser()
    p.add_argument("selection", nargs="*")
    p.add_argument("--limit", type=int, default=120)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    states = {x["job"]: x["state"] for x in csv.DictReader(Path("results/v4/jobs.csv").open())}
    already = {}
    for line in Path("logs/v4/submitted.jsonl").read_text().splitlines():
        v = json.loads(line)
        already[normalize(shlex.join(v["command"]))] = states.get(v["job"], "NEW")
    remaining = a.limit
    for group in a.selection or CAT:
        if group not in CAT:
            print("#", group, "locked or unavailable")
            continue
        counts = Counter()
        for tag, minutes, opts, cmd in CAT[group]:
            state = already.get(normalize(cmd), "missing")
            counts[state] += 1
            if a.selection and remaining > 0 and state == "missing":
                print("python3 jobs/v4_submit.py", *(shlex.split(opts)), tag, minutes, cmd)
                remaining -= 1
            if a.all and state != "missing":
                print("#", tag, state)
        if not a.selection or a.all:
            print("#", group, dict(counts))


if __name__ == "__main__":
    checklist()
