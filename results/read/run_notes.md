# Validation-run notes: timing, problems, fixes

Running notes from the placeholder validation runs, 18–19 Oct 2026, on Riyansh's laptop (16 logical cores, 16 GB RAM, no GPU). Gemma-2-2b-it, 3,528 train and val prompts, all three read points on real states.

## Timing

| run | workers | wall time | notes |
|---|---|---|---|
| random labels, 1-shuffle floor, A_prompt noise | 16 | ~6 min | before the real A_prompt |
| random labels, 1-shuffle floor, real A_prompt | 16 | 9.7 min | |
| planted labels, 1-shuffle floor, real A_prompt | 16 | 14.5 min | |
| random labels, 20-shuffle floor | 16 | stopped after ~90 min | memory thrash, see below |
| random labels, 20-shuffle floor | 6 | 57 min | 192 probe fits |

**Where the 57 minutes went** (random labels, 6 workers):
- **59 true-label linear fits:** 2,213 s in all. That includes one 1,843 s fit; without it, about 6 s per fit.
- **100 shuffled-label linear fits:** 984 s, about 10 s each. A few took 1–2 minutes.
- **3 MLP fits:** 13 s.
- **The bootstrap:** about 3 minutes after the last fit.

## Problems and what was done

1. **Memory thrash with 16 workers.** Committed memory reached 27.6 of 30.7 GB, about 175,000 page faults a second. Chrome held 5.8 GB and VS Code 1.3 GB, and the run about 5 GB across 17 processes. joblib's workers were killed and restarted throughout ("A worker stopped while some jobs were given to the executor"). **Fix:** `run_read --jobs` caps the workers, now 6, and one progress line is printed per fit (commit 7969251).
2. **One fit took 31 minutes:** the M19 harmfulness control, A_prompt at layer 8, mean-pooled, with v projected out. Rerun alone on one core, the same fit takes 0.5–3 s per C value, with 78–163 lbfgs iterations, as fast as the unablated fit. So the time was not the fit. It was the machine stalling: workers blocked under memory pressure, or the worker pool restarting. No code change; see item 4.
3. **The one-shuffle floor was unreliable.** With planted labels, a single shuffle read 0.42 (A_prompt) and 0.59 (A_peek). With 20 shuffles on random labels, single shuffles ranged 0.36–0.60 while their means sat at 0.486–0.511, each interval covering 0.5. **Fix:** the floor is the mean of 20 permutations (commit 33ff3dc).
4. **Open:** whether to run the CV search in-process, with BLAS threads instead of worker processes, which would avoid the pool's memory copies and restarts. To be benchmarked once the planted run finishes, so it doesn't compete with it.
