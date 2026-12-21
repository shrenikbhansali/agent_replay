# LAPS on TRACE, from archival capacity to replay exposure

20 December 2026 · [Study plan](717_pre.md) · [Independent reconstruction](../src/laps717.py) · [Audit receipt](../results/program/717/verified.json) · [By stage](../results/program/717/stages.csv) · [By source](../results/program/717/tasks.csv)

[LAPS, §4.1](https://arxiv.org/pdf/2609.32499) studies eight-task TRACE at 5,000 training examples per task. It discusses both a 1% replay budget and equal proportions in prompt alignment. The implementation illustrates why replay capacity, draws and the weighting of a training loss each require separate documentation. We used the pinned code as a specification and the original TRACE 5000 **training** records. This is a reproduction of a schedule, with no model run.

The [documented entry point](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/scripts/run_laps.sh#L106-L126) passes stage zero to its lower-level launcher. The [buffer script](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/scripts/prepare_replay_buffers.sh#L8-L23) prepares a 50-row history after each stage before the last. Each history contains a different number of examples from each task. The [builder](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/experiments/build_gold_replay_buffer.py#L35-L57) resets a deterministic source-specific shuffle and takes the required prefix. It divides the capacity by the number of tasks seen and allocates the remainder to the earliest ones. Every later retained row from a given task was already selected when it first joined memory. Thus one can implement the same series of archives online by trimming the previous retained subsets and adding a small prefix of the incoming task.

## Raw counts

| Incoming task | Previous tasks | Previously retained rows still in buffer | New rows entering buffer | Distinct so far | Conditional steps | Conditional earlier draws |
|---|---:|---:|---:|---:|---:|---:|
| FOMC | 1 | 0 | 50 | 50 | 120 | 120 |
| MeetingBank | 2 | 25 | 25 | 75 | 280 | 560 |
| Py150 | 3 | 34 | 16 | 91 | 200 | 600 |
| ScienceQA | 4 | 38 | 12 | 103 | 120 | 480 |
| NumGLUE-cm | 5 | 40 | 10 | 113 | 200 | 1,000 |
| NumGLUE-ds | 6 | 42 | 8 | 121 | 200 | 1,200 |
| 20Minuten | 7 | 43 | 7 | 128 | 280 | 1,960 |

In the seven histories the **350 raw positions correspond to 128 distinct rows and 128 distinct normalized prompts**. Capacity is 1% of one 5,000-row task. At stage eight the buffer represents 50 of the 35,000 earlier rows, about 0.143%. C-STANCE provides eight positions and each other earlier task seven.

## What is conditional

The [fast-stage command](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/scripts/run_laps_full_stream.sh#L341-L356) uses a global current batch of 128 and the per-task-one mode. The [step calculation](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/experiments/train_trace_simplex_stch_stage.py#L2734-L2746) rounds up batches before multiplying by epochs. The [logical schedule](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/experiments/train_trace_simplex_stch_stage.py#L871-L889) reshuffles each source as needed and visits one row from each prior source at each step. If the full raw sets survive preprocessing, each stage uses 40 steps per epoch. Under this assumption the schedule supplies **5,920 logical past draws** across the seven updates. At the last update each of the 50 rows appears 35 or 40 times.

This is the replay index schedule for that phase only. The [input preparation](https://github.com/Multimedia-Analytics-Laboratory/LAPS/blob/3b41493fc5a7ac79c1f980dcdf7964a71a171dc0/experiments/train_trace_simplex_stch_stage.py#L108-L142) can discard overlength rows from both pools. We did not reconstruct the authors' tokenizer-level survival, objective weighting, number of physical forwards per row, preference replicates or optimization history. Do not equate these raw counts to realized replay intensity. For our experiments list the total buffer after filtering, the actual earlier answer tokens that enter successful gradient steps, and the number of distinct records behind those presentations.
