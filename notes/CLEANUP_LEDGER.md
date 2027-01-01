# Cleanup and Storage Ledger

Maintained from 21 December 2026 to keep Scratch within the 1,000,000-file inode quota and 1,024 GB disk quota without affecting any active, certified, or referenced research artifact.

## Invariants (never deleted)
- `logs/` (all Slurm logs, command manifests, job ID lists — required by `src/cl_usage.py` for cumulative GPU-hour accounting)
- `results/program/` (all certified outputs, `checked.json`, CSVs, and archives)
- `src/`, `notes/`, `paper/`, `jobs/`, `env/`, `models/`
- Any `runs/` directory created on/after 18 Dec 2026 or referenced by any study `>= 460`, `paper/replay/`, or live Slurm job.

## Batch 1 — Strictly pre-Dec-18 unreferenced `runs/` directories
- **Date / Job:** 2026-12-21 ~07:20 UTC, CPU job `7862005` (`ed-clean1`), log [ed-clean1-7862005.log](../logs/ed-clean1-7862005.log)
- **Full JSON manifest:** [cleanup_batch1_manifest.json](../logs/cleanup_batch1_manifest.json)
- **Safety verification:** Verified every prefix had `max(mtime) < 2026-12-18 00:00 UTC` AND zero regex matches across all `src/*.py` (unnumbered or study `>= 460`), all `paper/replay/*`, and all `results/program/<n>=460/**/checked.json`.
- **Freed:** 305 directories, **10,969 files/inodes**, **11.90 GB** (Scratch: 962,081 → 951,114 files; 746.8 → 743.2 GB).
- **Deleted prefixes (15):** `alternatives414` (12 dirs, 0.11 GB), `basis327` (3 dirs, 2.41 GB), `duel428` (144 dirs, 0.50 GB), `inside448` (18 dirs, 0.80 GB), `native436` (2 dirs, 0.11 GB), `pair423` (18 dirs, 1.91 GB), `pending432` (38 dirs, 4.13 GB), `resample317` (3 dirs, 0.10 GB), `scale413` (12 dirs, 0.80 GB), `student454` (6 dirs, 0.33 GB), `timeout` (1 dir, <0.01 GB), `workflow420` (12 dirs, 0.68 GB), `write242` (14 dirs, 0.01 GB), `write260` (8 dirs, 0.01 GB), `write264` (14 dirs, 0.01 GB).
- **Regeneration:** All summary tables and reports remain intact in `results/` and `notes/`; raw run directories can be regenerated from the corresponding scripts in `src/` and GPU manifests in `logs/cl_*_commands.txt` if ever needed.

## Batch 2 — Transitive-closure unreferenced pre-Dec-18 `runs/` directories
- **Date / Job:** 2026-12-21 07:24–07:25 UTC (02:24–02:25 EST), CPU job `7862029` (`ed-clean2`), log [ed-clean2-7862029.log](../logs/ed-clean2-7862029.log)
- **Full JSON manifest:** [cleanup_batch2_manifest.json](../logs/cleanup_batch2_manifest.json)
- **Safety verification:** Computed the transitive local-module import closure starting from all `src/*` study scripts `>= 460` plus core utilities (`cl_usage`, `schoollm`, `joint674`, `seal511`), all `paper/replay/*` files, and all `results/program/<n>=460/**/checked.json`. Verified every deleted prefix had `max(mtime) < 2026-12-18 00:00 UTC` AND zero references anywhere in the transitive closure or live Slurm jobs.
- **Freed:** 88 prefixes, 2,139 directories, **84,200 files/inodes**, **91.87 GB** (Scratch dropped to **650.2 / 1,024.0 GB (63.5%)** and **866,966 / 1,000,000 files (86.7%)**).
- **Cumulative freed (Batches 1–2):** 103 prefixes, 2,444 directories, **95,169 files/inodes**, **103.77 GB**.
- **Regeneration:** All deleted directories were pre-Dec-18 exploratory runs superseded by the `>= 460` audited program; their summary records remain in `results/`, `notes/`, and `logs/`, and raw artifacts can be regenerated from the preserved `src/` scripts and `logs/cl_*_commands.txt` manifests.

## Batch 3 — Strictly unreferenced pre-Dec-21 `runs/` directories
- **Date / Job:** 2026-12-24 07:12–07:13 UTC, CPU job `7955377` (`bx-clean3`), log [bx-clean3-7955377.log](../logs/bx-clean3-7955377.log)
- **Full JSON manifest:** [cleanup_batch3_manifest.json](../logs/cleanup_batch3_manifest.json)
- **Safety verification:** Verified every deleted prefix had `max(mtime) < 2026-12-21 00:00 UTC` AND zero regex matches across all `paper/**`, all `jobs/**`, all `src/*.py` (unnumbered or study `>= 748`), and all `results/program/{919,119*,12*}/**/checked.json`. Eight candidate prefixes with helper references (`train664`, `paired533`, `update556`, `rect715`, `repeat734`, `evolve704`, `fixed513`, `replay639`) and three with script references (`call690`, `live305`, `rare389`) were preserved untouched.
- **Freed:** 232 directories, **10,321 files/inodes**, **59.11 GB** (Scratch dropped from **1,018.2 → 963.2 GB** and **955,857 → 945,560 files**).
- **Deleted prefixes (7):** `storage503` (30 dirs, 25.97 GB), `sequence500` (16 dirs, 10.50 GB), `skills_fit_olmo13` (6 dirs, 7.52 GB), `skills_fit_olmo7` (12 dirs, 4.82 GB), `clone470` (6 dirs, 3.97 GB), `long_clinc_olmo1` (78 dirs, 3.43 GB), `calls_olmo7` (84 dirs, 2.92 GB).

## Batch 4 — Strictly unreferenced pre-Dec-22 legacy `runs/` prefixes (`< 748`)
- **Date / Job:** 2026-12-26 ~03:20 UTC, CPU job `7979686` (`bx-clean4`), log [bx-clean4-7979686.log](../logs/bx-clean4-7979686.log)
- **Full JSON manifest:** [cleanup_batch4_manifest.json](../logs/cleanup_batch4_manifest.json)
- **Safety verification:** Verified every deleted prefix had `max(mtime) < 2026-12-22 00:00 UTC` AND zero regex matches across all `paper/**`, all `jobs/**`, all active/v3 `src/*.py` (`>= 748` and `exp13xx`), and all certified `results/` checked manifests.
- **Freed:** 127 legacy prefixes, 2,632 directories, **94,514 files/inodes**, **54.97 GB** (Scratch dropped from **963.5 GB / 941.1k files** to **918.5 GB / 846.9k files**, leaving ample headroom for v3 ICE experimental banks and checkpoints).

## Batch 5 — Cache cleanup and identical archived adapters

**30 December 2026 UTC** · [Checkpoint receipt](cleanup_batch5.jsonl) · [Experimental design](../PAPER_V4_COLLECTION.md)

- Scratch usage fell from 1,071,936,852 to 1,049,745,228 KiB against a 1,073,741,824 KiB quota. Free space rose from **1.72 to 22.88 GiB**. File count fell from 910,853 to 910,246. These are account snapshots and include concurrent small files.
- Cleared 343 old cached package archives, 30 old package index files and six abandoned partial model downloads, about 5.20 GB in total. Installed environments, complete models and home were left in place.
- CPU jobs `8091280` and `8091494` checked for duplicate weights. A sample identified candidates, then whole-file SHA-256 checks identified 153 groups. No additional copies were identified in the oral and v4 pass. CPU job `8091500` processed 35 groups and stopped at a guard on nested paths. After checking those groups and the nested paths, `8091634` processed the remaining 118.
- Within each group verified source ownership, metadata, size, age, full digest and direct byte equality. Replaced 293 redundant files atomically with hard links to retained archived weights, saving 17,528,170,096 logical bytes. Verified all 446 names resolve to the correct retained files, with exact sizes, link counts and write bits removed. No run directories, unique weights, experiment records, papers or logs were removed.

**Reusing a checkpoint.** All original names remain readable. Entries in one group now share an inode, including permissions and timestamp. Never change permissions or write through a shared name. For editing, copy the checkpoint to a fresh output path first. For a full reversal, copy each listed path to its own temporary file in the same directory, verify its SHA-256, set its original mode and modification time on the copy, then atomically replace that one name. Check available space first. Each receipt row records a group's digest, size in bytes, original octal mode and per-path modification time in nanoseconds. Paths are relative to the v4 worktree on ICE.

## Batch 6 — Public OLMo 2 cache on ICE

30 December 2026 UTC · CPU job `8097313` · [12-shard receipt](cleanup_batch6.json)

The old SFT and DPO variants of OLMo 2 13B were outside the active panel. Removed only the six public weight shards in each of `../research/models/olmo13s` and `../research/models/olmo13d`. These are linked into the v4 worktree. Checked ownership, link count, size, complete local SHA-256 against the pinned manifest and the public repository's exact revision, and a live byte-range download before eviction. Rechecked inode and modification time at removal. Retained configs, tokenizers, model indices, trained adapters and all results. No home files changed.

Freed 54,864,997,770 bytes (51.10 GiB). Scratch usage changed from 1,053,734,776 to 1,000,155,816 KiB including concurrent jobs. For a future experiment that needs either variant, use `python3 jobs/v4_submit.py --cpu --cpus 2 --mem 6 restore-olmo13s 90 python3 jobs/v4_restore_batch6.py olmo13s` from the v4 tree, or replace `olmo13s` with `olmo13d`. Check roughly 26 GiB of free space per variant. The [restorer](../jobs/v4_restore_batch6.py) verifies every shard before installation.

## Batch 7 · Verified public weight downloads

1 January 2027 UTC · [12 files with revisions and checksums](cleanup_batch7.json) · [Advice campaign](../results/v4/signed_advice/README.md)

The 1 TiB scratch quota interrupted writes during the first training batch. Removed 76,507,397,050 bytes (71.25 GiB) of inactive public pretrained weights in the shared research model cache. The keys are `olmo1`, `olmo1s`, `olmo1d`, `olmo7s`, `olmo7d`, `zs` and `gemma412`. Before each eviction, checked the pinned repository revision, public file size and digest, a live byte-range sample, ownership, link count and complete local SHA-256. Rechecked inode, modification time and size. Job 8161856 verified the last file. All configurations, model indices, tokenizers, trained adapters and experiment records remain. No home files changed.

The existing [restorer](../jobs/v4_restore_batch6.py) now handles both receipts. From the v4 tree with sufficient capacity, run `python3 jobs/v4_submit.py --cpu --cpus 2 --mem 6 restore-olmo7s 90 python3 jobs/v4_restore_batch6.py olmo7s` with the desired key. Restoration verifies each shard before installation. The signed-advice queue reserves space for jobs in flight and leaves 3 GiB of headroom when quota data are available.
