"""Fast GPU re-cross for certified Study 921-APIGen runs using clean BPE-safe canonical prefixes
`tool_name` (ending cleanly before `' {"'` so OLMo's BPE token `' {"'` is never split!).
Reuses the exact saved sealed adapters (`parent.safetensors`, `T2.safetensors`, `U2.safetensors`)
and exact saved `logp.npz` selector scores from `runs/apigen921_*` — ZERO retraining!
"""
import sqlite3
import glob, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import apigen921 as ap
import calibrate916 as cal916
import schoollm as core
from couple833 import t, gen

OUT = ROOT / "results/program/921_apigen_cross"
VIEWS = ("D", "F", "R", "L")


def decode_clean_prefixes(r, prompts, prefixes, max_new=96, bs=64):
    """Tokenize `chat(prompt) + prefix` as ONE string (avoiding any BPE boundary split!)
    and force-continue from that exact token sequence.
    """
    import torch
    tok = r.tok
    old_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    seqs = [tok.encode(gen.chat(tok, p) + pref, add_special_tokens=False) for p, pref in zip(prompts, prefixes)]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    texts = [""] * len(seqs)
    with torch.inference_mode():
        for off in range(0, len(order), bs):
            idxs = order[off:off + bs]
            chunk = [seqs[u] for u in idxs]
            ml = max(len(s) for s in chunk)
            inp = torch.full((len(chunk), ml), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(chunk), ml), dtype=torch.long, device="cuda")
            for bi, s in enumerate(chunk):
                inp[bi, ml - len(s):] = torch.tensor(s, dtype=torch.long, device="cuda")
                att[bi, ml - len(s):] = 1
            out = r.net.generate(
                input_ids=inp, attention_mask=att, max_new_tokens=max_new,
                do_sample=False, use_cache=True, pad_token_id=pad_id, eos_token_id=eos_id,
            )
            for bi, u in enumerate(idxs):
                nt = out[bi, ml:].tolist()
                if eos_id in nt:
                    nt = nt[:nt.index(eos_id)]
                txt = tok.decode(nt, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                texts[u] = prefixes[u] + txt
    tok.padding_side = old_side
    return texts


def run_gpu(m, targets_csv):
    """`targets_csv`: comma-separated `seed:arm` pairs whose certified 921_apigen runs exist."""
    import torch
    t0 = time.monotonic()
    slurm = os.environ["SLURM_JOB_ID"]
    bench = ap.build_apigen_stream()
    dev_prompts = [ap.render_prompt(x["q"], 3, vw, bench, exclude_key=x["key"]) for x in bench["dev_eval"] for vw in VIEWS]
    # Clean BPE-safe prefix: tool name ONLY (so model naturally generates ' {"param": ...}' with intact BPE token!)
    oracle_prefixes = [x["action"] for x in bench["dev_eval"] for _ in VIEWS]

    d = ROOT / "runs" / f"recross_apigen_{m}_{slurm}"
    d.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    r = t.actor(m, d, 92101, 1e-4)

    all_out = {}
    for pair in targets_csv.split(","):
        seed, arm = pair.split(":")
        chk = json.loads((ROOT / "results/program/921_apigen" / m / seed / arm / "checked.json").read_text())
        rdir = ROOT / "runs" / f"apigen921_{m}_{seed}_{arm}_{chk['gpu']}"
        cross = {}
        for tg, fn in (("0", "parent.safetensors"), ("T2", "T2.safetensors"), ("U2", "U2.safetensors")):
            core.loadweights(r, rdir / fn)
            r.net.eval()
            cross[tg] = decode_clean_prefixes(r, dev_prompts, oracle_prefixes, max_new=96, bs=64)
        all_out[pair] = dict(gpu_orig=chk["gpu"], cross=cross)
        print(f"[recross-apigen] decoded {m} {pair} ({time.monotonic()-t0:.1f}s)", flush=True)

    (d / "cross.json").write_text(json.dumps(all_out, separators=(",", ":")) + "\n")
    seal = dict(
        model=m, targets=targets_csv, job=slurm, gpu=torch.cuda.get_device_name(0),
        cross_sha=ap.sha_file(d / "cross.json"), code_sha=ap.sha_file(Path(__file__)),
        elapsed_sec=round(time.monotonic() - t0, 2),
    )
    (d / "sealed.json").write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(f"[recross-apigen] SEALED {m} ({targets_csv}) in {seal['elapsed_sec']}s", flush=True)


def run_verify(job, m, targets_csv):
    d = ROOT / "runs" / f"recross_apigen_{m}_{job}"
    seal = json.loads((d / "sealed.json").read_text())
    assert seal["job"] == job and seal["cross_sha"] == ap.sha_file(d / "cross.json")
    all_out = json.loads((d / "cross.json").read_text())
    bench = ap.build_apigen_stream()
    tools = bench["tools"]
    tool_idx = {nm: i for i, nm in enumerate(tools)}
    y_true = np.array([tool_idx[x["action"]] for x in bench["dev_eval"]], dtype=np.int64)
    novel_m = np.array([bool(x["novel_strict"]) for x in bench["dev_eval"]], dtype=bool)
    seen_m = ~novel_m

    OUT.mkdir(parents=True, exist_ok=True)
    summary_all = {}
    for pair in targets_csv.split(","):
        seed, arm = pair.split(":")
        blk = all_out[pair]
        rdir = ROOT / "runs" / f"apigen921_{m}_{seed}_{arm}_{blk['gpu_orig']}"
        z = np.load(rdir / "logp.npz")
        E_gpu, S_sel = {}, {}
        for tg in ("0", "T2", "U2"):
            txts = blk["cross"][tg]
            em = np.zeros((256, 4), dtype=float)
            for i, x in enumerate(bench["dev_eval"]):
                for vi in range(4):
                    em[i, vi] = ap.grade_text(txts[4 * i + vi], x)["joint"]
            E_gpu[tg] = em
            dlp = z[f"dev_{tg}"].astype(np.float64)
            alp = z[f"arch_{tg}"].astype(np.float64)
            u_ap = np.stack([cal916.fit_prior(alp[:, vi, :])[0] for vi in range(4)], axis=0)
            S_sel[tg, "raw_name"] = (dlp.argmax(-1) == y_true[:, None]).astype(float)
            S_sel[tg, "arch_prior"] = ((dlp + u_ap[None, :, :]).argmax(-1) == y_true[:, None]).astype(float)

        cross_sum = {}
        for tg in ("T2", "U2"):
            for sr in ("raw_name", "arch_prior"):
                for vw_nm, vw_sl in (("all", slice(0, 4)), ("D", slice(0, 1))):
                    for sub_nm, mask in (("all_nonempty", np.ones(256, dtype=bool)), ("strict_novel", novel_m), ("seen_nonempty", seen_m)):
                        v00 = 100.0 * float((S_sel["0", sr] * E_gpu["0"])[mask, vw_sl].mean())
                        v10 = 100.0 * float((S_sel[tg, sr] * E_gpu["0"])[mask, vw_sl].mean())
                        v01 = 100.0 * float((S_sel["0", sr] * E_gpu[tg])[mask, vw_sl].mean())
                        v11 = 100.0 * float((S_sel[tg, sr] * E_gpu[tg])[mask, vw_sl].mean())
                        cross_sum[f"{tg}_{sr}_{vw_nm}_{sub_nm}"] = dict(
                            n=int(mask.sum()), v00=round(v00, 2), v10=round(v10, 2), v01=round(v01, 2), v11=round(v11, 2),
                            gain=round(v11 - v00, 2),
                            sel=round(0.5 * ((v10 - v00) + (v11 - v01)), 2),
                            exec=round(0.5 * ((v01 - v00) + (v11 - v10)), 2),
                            inter=round(v11 - v10 - v01 + v00, 2),
                        )
        summary_all[pair] = cross_sum
        print(f"[recross-apigen-v] {m} {pair}:", flush=True)
        for k in ("U2_raw_name_D_all_nonempty", "U2_arch_prior_D_all_nonempty", "U2_arch_prior_D_strict_novel", "U2_arch_prior_D_seen_nonempty", "T2_arch_prior_D_strict_novel"):
            c = cross_sum[k]
            print(f"  {k:32s}: 00={c['v00']:5.2f} 10={c['v10']:5.2f} 01={c['v01']:5.2f} 11={c['v11']:5.2f} | gain={c['gain']:+5.2f} sel={c['sel']:+5.2f} exec={c['exec']:+5.2f}", flush=True)

    p_sum = OUT / f"{m}_{job}_summary.json"
    p_sum.write_text(json.dumps(summary_all, indent=2, sort_keys=True) + "\n")
    (OUT / f"{m}_{job}_checked.json").write_text(json.dumps(dict(
        gpu=job, cpu=os.environ["SLURM_JOB_ID"], sealed=ap.sha_file(d / "sealed.json"), summary=ap.sha_file(p_sum),
    ), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    cmd, *rest = sys.argv[1:]
    if cmd == "run":
        run_gpu(*rest)
    elif cmd == "verify":
        run_verify(*rest)
    else:
        raise SystemExit("Usage: run MODEL TARGETS_CSV | verify GPU_JOB MODEL TARGETS_CSV")
