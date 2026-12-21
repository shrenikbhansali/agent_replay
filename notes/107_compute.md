# Operational notes during the paid XNLI phase

These notes do not alter the frozen statistical protocol. No new panel,
seed, method or outcome selection. All jobs execute exactly the request
signature dd43023b103524a552f81a96f642cd646b99a5068811257b10f6b68e62c64fb4.

H200 job 7768323 (sid 3 quota) exceeded its 25-minute allocation after
reading the first 8,192 in 234.35 seconds. Slurm rejected a time increase.
Retried in 7768660 with the same signature on H200 (initial block 77.83 s).
The other arms were independent, so dependencies on 7768331 and 7768339
were moved to completed jobs without increasing the concurrency limit.
See logs/xp3time.txt. No partial response used. The billed time remains.

2026-12-15 13:45 UTC. H100 job 7768336 (sid 2 stopped) read 8,192 in
536.63 seconds. Every other 7B H100 acquisition read 8,192 in 82.56 to
82.96 seconds. At 11m44s of 25m no first-wave response, score, or
estimate has been returned and the pilot is still incomplete. Projecting
50,000 at that rate requires ~55m. Classify as infrastructure failure
if still no first-wave response after 12 minutes and measured throughput
is below a third of comparable runs. Stop that unresponsive job for speed
and retry only that identical job on a different H100. Retain logs and
cost. No alternative is chosen between completed results, and there is
no rule rejecting a completed job based on speed. Keep successful
per-arm timing observations regardless of duration. Avoid the two
observed slow nodes for validation and the length sensitivity jobs.

Job 7768740 used the wrong interface to the CPU script, which computes a
source hash as its first step. No analysis ran. Rerun as 7768748 on the
actual file, successful. The independent permutation simulation passed
synthetic tests in 7768642. The floor proof was checked independently
via exact Bernstein coefficients by 7768511.

Job 7768336 was stopped at 12m11s under that condition with only a first-wave 
mask. Retry 7768758 at the same signature on H100 succeeded. Job 7768660
also succeeded. The 24 paid reports were complete by 13:55:25 UTC.
Job 7768773, held by afterok dependencies on 7768331, 7768660 and 7768758,
started at 13:55:28 UTC. Code hashes from the original launch all match.
Accounting before validation 55.0606 GPU hours including all past runs.
The estimate commitment 7768773 is
ac1a199d00e89569b766f15ff1a48d9e954a012aa15896d89202f9051e5bd9ff,
13:56:06 UTC. Jobs 7768892–7768909 measure only committed validation
lists plus controls. At 14:03 UTC sid 3 slot 1 (7768897) recorded
219.87s for 8192. Conditional retry 7768991 (afternotok) has the
identical signature with a longer allocation. Moved the unrelated
7768902 behind 7768900. The new dependency keeps concurrency at eight
and maximum including reservations below 59.55 hours. Exclude the
observed slow host in 110. No prospective statistical change.
Slow slot 3/0 (7768902) eventually took 327.03 s per first 8,192.
Its conditional retry 7769123 was cancelled by the scheduler without an
allocation when 7768902 finished in 475 s. To avoid delaying independent
work, 7768904 ran after 7768905. Job 7768897 timed out at 14:12:31 UTC.
The signature-preserving retry 7768991 took 78.94 s for its first block.
With 17/18 receipts, CPU validation job 7769238 requires its successful
completion. At 14:14 UTC used 56.7747 GPU hours (57.3269 including the
remaining reservation). Nothing from the expired worker is used.
The retry finished with all 35,650 scores. Validation 7769238 succeeded
at 14:19 UTC. All repeat/anchor checks passed at grade level. All cases
and all 10,176 estimates were written to results/xnli. Total allocation
56.85 hours. CPU chains 7769378–7769393 evaluate the integrated laws,
auxiliary endpoints and literal permutation replays. No model calls.
Token preparation 7769353 ran after successful validation and fixed
sensitivity launch 03474ebc8fa5ad9f1fa31eba7b2eaef8730542b79efc573d1f2780343a6320a0.
Length jobs 7769407–7769412, three each on H100 and H200, max including
these reservations 59.65 hours.
