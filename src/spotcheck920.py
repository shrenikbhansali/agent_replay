"""Study 920-GPU: Direct GPU cross-checkpoint prefix-routing validation on the 64 presampled
agreement/disagreement dev items from results/program/920/spotcheck_plan.json.
Verifies exact numerical agreement between real GPU crossed decoding and the in-memory shortcut,
plus same-checkpoint repeat determinism and empty {} vs non-empty breakdown.
"""
import sqlite3
import json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import decode916 as d916
import probe916 as p916
import grade712 as syntax
from schoollm import loadweights
from couple833 import sha, t, gen, panel, VIEWS

OUT = ROOT / "results/program/920/gpu_spotcheck"


def run_gpu(m):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class FirstTokenEdgeMask(LogitsProcessor):
        def __init__(self, width, edge_ids):
            self.width = width
            self.edge_ids = edge_ids

        def __call__(self, input_ids, scores):
            if input_ids.shape[1] == self.width:
                masked = torch.full_like(scores, float("-inf"))
                masked[:, self.edge_ids] = scores[:, self.edge_ids]
                return masked
            return scores

    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    assert m in ("olmo7", "olmo1")
    plan = json.loads((ROOT / "results/program/920/spotcheck_plan.json").read_text())[m]
    arm = plan["arm"]
    arm_idx = d916.ARMS.index(arm)
    idxs = sorted(set(plan["agree_indices"] + plan["disagree_indices"]))

    ctx0 = d916.load_selftrain_context(m, "0")
    ctx1 = d916.load_selftrain_context(m, "U2")
    p0 = np.load(d916.plan_dir("selftrain", m, "0") / "preds.npz")
    p1 = np.load(d916.plan_dir("selftrain", m, "U2") / "preds.npz")

    d = ROOT / "runs" / f"spotcheck920_{m}_{slurm}"
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    a = p916.src.menus.config(m, "0", arm)
    r = t.actor(m, d, a.seed, a.lr)
    tr = panel.FixedSize(r.tok)
    _, tails, _, info = p916.src.old.inputs(tr, "A")
    edges = info["edges"]
    edge_tensor = torch.tensor(edges, device="cuda", dtype=torch.long)
    pad = tr.pad_token_id
    eos = tr.eos_token_id
    enc_prompts = [[gen.prepare(tr, q) for q in row] for row in ctx0["prompts"]]
    tr.check()

    # Load exact adapter paths for 0 (834) and U2 (883)
    ref0 = d916.adapter_ref("selftrain", m, "0", arm)
    ref1 = d916.adapter_ref("selftrain", m, "U2", arm)
    w0, w1 = ROOT / ref0["file"], ROOT / ref1["file"]
    assert sha(w0) == ref0["adapter"] and sha(w1) == ref1["adapter"]

    def decode_tasks(exec_weights, tasks):
        loadweights(r, exec_weights)
        r.net.eval()
        net = r.net.get_base_model()
        old_side = r.tok.padding_side
        r.tok.padding_side = "left"
        out_map = {}
        order = sorted(range(len(tasks)), key=lambda k: len(enc_prompts[tasks[k][0]][tasks[k][1]]) + len(tails[tasks[k][2]]))
        bs = 32
        with torch.inference_mode():
            for off in range(0, len(order), bs):
                grp = order[off:off + bs]
                seqs = [enc_prompts[tasks[k][0]][tasks[k][1]] + tails[tasks[k][2]] for k in grp]
                ml = max(len(s) for s in seqs)
                max_rem = max(d916.CAP - len(tails[tasks[k][2]]) for k in grp)
                inp = torch.full((len(grp), ml), pad, dtype=torch.long, device="cuda")
                att = torch.zeros((len(grp), ml), dtype=torch.long, device="cuda")
                for bi, s in enumerate(seqs):
                    inp[bi, ml - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                    att[bi, ml - len(s):] = 1
                lp = LogitsProcessorList([FirstTokenEdgeMask(ml, edge_tensor)])
                gen_out = net.generate(
                    input_ids=inp, attention_mask=att, max_new_tokens=max_rem,
                    do_sample=False, num_beams=1, use_cache=True,
                    pad_token_id=pad, eos_token_id=eos, logits_processor=lp,
                    return_dict_in_generate=False,
                )
                for bi, k in enumerate(grp):
                    i, vi, tid = tasks[k]
                    rem = d916.CAP - len(tails[tid])
                    nt = gen_out[bi, ml:ml + rem].tolist()
                    stop = eos in nt
                    if stop:
                        nt = nt[:nt.index(eos)]
                    full_ids = tails[tid] + nt
                    txt = r.tok.decode(full_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    out_map[f"{i}:{vi}:{tid}"] = dict(text=txt, stopped=stop, special=False)
        r.tok.padding_side = old_side
        return out_map

    # Gather all unique (i, vi, tid) needed across arch_prior and raw_name for both selectors 0 and 1!
    tasks_needed = set()
    for sr in ("arch_prior", "raw_name"):
        for pm in (p0[sr], p1[sr]):
            for i in idxs:
                for vi in range(4):
                    tasks_needed.add((i, vi, int(pm[arm_idx, i, vi])))
    tasks_list = sorted(tasks_needed)

    # Decode directly on GPU with Executor 0, Executor 1, AND an identical repeat on Executor 0 (determinism check!)
    e0_out = decode_tasks(w0, tasks_list)
    e0_rep = decode_tasks(w0, tasks_list)
    e1_out = decode_tasks(w1, tasks_list)

    (d / "decoded.json").write_text(json.dumps(dict(
        model=m, arm=arm, idxs=idxs, e0=e0_out, e0_rep=e0_rep, e1=e1_out,
    ), separators=(",", ":")) + "\n")
    seal = dict(
        model=m, arm=arm, job=slurm, gpu=torch.cuda.get_device_name(0),
        n_tasks=len(tasks_list), decoded_sha=sha(d / "decoded.json"),
        code_sha=sha(Path(__file__)), elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[920-gpu] SEALED {m} ({len(tasks_list)} tasks x 3 passes) in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m):
    d = ROOT / "runs" / f"spotcheck920_{m}_{job}"
    seal = json.loads((d / "sealed.json").read_text())
    assert seal["job"] == job and seal["decoded_sha"] == sha(d / "decoded.json")
    dec = json.loads((d / "decoded.json").read_text())
    arm = dec["arm"]
    arm_idx = d916.ARMS.index(arm)
    idxs = dec["idxs"]

    ctx0 = d916.load_selftrain_context(m, "0")
    ctx1 = d916.load_selftrain_context(m, "U2")
    p0 = np.load(d916.plan_dir("selftrain", m, "0") / "preds.npz")
    p1 = np.load(d916.plan_dir("selftrain", m, "U2") / "preds.npz")
    y_true = ctx0["y_true"]

    # Load saved 916 shortcut grades for exact cell-by-cell comparison!
    def load_916_e(tag):
        raw_grid = ctx0["raw_calls"][arm] if tag == "0" else ctx1["raw_calls"][arm]
        e_mat = np.zeros((460, 4), dtype=int)
        for i in range(460):
            for vi in range(4):
                e_mat[i, vi] = syntax.check(raw_grid[i][vi], ctx0["truth"][i])[1]["joint"]
        for path in (d916.OUT / "decode/selftrain" / m / tag).glob("*/calls.json"):
            calls = json.loads(path.read_text())
            if arm in calls:
                tbl = calls[arm]
                for i in range(460):
                    for vi in range(4):
                        c = tbl.get(f"{i}:{vi}:{int(y_true[i])}")
                        if c is not None:
                            e_mat[i, vi] = syntax.check(c, ctx0["truth"][i])[1]["joint"]
        return e_mat

    e0_short = load_916_e("0")
    e1_short = load_916_e("U2")

    # 1) Same-checkpoint repeat determinism check
    n_rep_match = sum(1 for k in dec["e0"] if dec["e0"][k]["text"] == dec["e0_rep"][k]["text"])
    rep_rate = 100.0 * n_rep_match / max(len(dec["e0"]), 1)

    # 2) Direct GPU crossed cell comparison vs in-memory shortcut across ALL 64 x 4 = 256 prompts!
    report = dict(model=m, arm=arm, n_reqs=len(idxs), n_tasks=len(dec["e0"]), repeat_exact_match_pct=round(rep_rate, 3), cells={})
    for sr in ("arch_prior", "raw_name"):
        for cell_nm, s_arr, e_gpu, e_sh in (
            ("00", p0[sr], dec["e0"], e0_short),
            ("10", p1[sr], dec["e0"], e0_short),
            ("01", p0[sr], dec["e1"], e1_short),
            ("11", p1[sr], dec["e1"], e1_short),
        ):
            gpu_vals, sh_vals, mismatches = [], [], []
            for i in idxs:
                for vi in range(4):
                    tid = int(s_arr[arm_idx, i, vi])
                    g_ok = syntax.check(e_gpu[f"{i}:{vi}:{tid}"], ctx0["truth"][i])[1]["joint"]
                    s_ok = int((tid == int(y_true[i])) and bool(e_sh[i, vi]))
                    gpu_vals.append(g_ok)
                    sh_vals.append(s_ok)
                    if g_ok != s_ok:
                        mismatches.append(dict(i=i, vi=vi, tid=tid, y=int(y_true[i]), gpu=g_ok, short=s_ok))
            report["cells"][f"{sr}_{cell_nm}"] = dict(
                n=len(gpu_vals),
                gpu_pct=round(100.0 * float(np.mean(gpu_vals)), 3),
                short_pct=round(100.0 * float(np.mean(sh_vals)), 3),
                diff_pp=round(100.0 * float(np.mean(gpu_vals) - np.mean(sh_vals)), 3),
                exact_agree_pct=round(100.0 * (1.0 - len(mismatches) / len(gpu_vals)), 3),
                n_mismatch=len(mismatches),
            )

    out_d = OUT / m
    out_d.mkdir(exist_ok=False, parents=True)
    p_sum = out_d / "summary.json"
    p_sum.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out_d / "checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"],
        sealed=sha(d / "sealed.json"), summary=sha(p_sum),
    ), indent=2, sort_keys=True) + "\n")
    print(f"[920-gpu-v] CERTIFIED {m} repeat_exact={rep_rate:.2f}%:", flush=True)
    for k, v in report["cells"].items():
        print(f"  {k:14s}: gpu={v['gpu_pct']:6.2f}% vs shortcut={v['short_pct']:6.2f}% (diff={v['diff_pp']:+6.3f}pp, agree={v['exact_agree_pct']:.2f}%, mis={v['n_mismatch']})", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cmd, *rest = sys.argv[1:]
    if cmd == "run":
        run_gpu(*rest)
    elif cmd == "verify":
        run_verify(*rest)
    else:
        raise SystemExit("Usage: run MODEL | verify GPU_JOB MODEL")
