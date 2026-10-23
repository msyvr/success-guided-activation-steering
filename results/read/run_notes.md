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
4. **The planted run paused for 16 hours.** The laptop was unplugged. Sleep was off only on AC (`powercfg /change standby-timeout-ac 0`); on battery it still sleeps after 3 minutes. It entered standby at about 00:23, hibernated at 09:15 on the battery budget, and was woken at 16:34. The process survived and resumed at fit 87. One shuffled fit, 83, logged 140 s, just before the sleep. **Lesson:** a long run needs the laptop plugged in, or the DC timeout raised as well.
5. **The floor's interval was too narrow, now fixed.** The interval of the 20-shuffle mean resampled only prompts and ignored the spread between shuffles, which is large: SD 0.06–0.10 with planted labels. **Fix:** each bootstrap resample also redraws the 20 permutations with replacement, from a generator of its own, so the shared prompt resamples are unchanged. On the planted run this widens the half-width from about ±0.025 to about ±0.045.
6. **The floor is above 0.5 when the labels have structure in the states. This needs the team.** In the planted run (6 workers, 1,007 minutes wall time including the 16-hour sleep, about 45 minutes awake), the 20-shuffle means were 0.517 (A_prompt), 0.526, 0.575 and 0.572 (A_peek at K = 1, 2 and 6) and 0.562 (A_steer). With the corrected interval, A_peek K2, K6 and A_steer still exclude 0.5. Isolated on A_peek L17 mean-to-K, K = 2, 255 positives in train:
   - 100 shuffles: mean **0.543 ± 0.005**, 79% of shuffles above 0.5;
   - with or without `class_weight="balanced"`, at C = 1e-3 and 1e-2: means 0.53–0.56, so the weighting is not the cause;
   - the same states and shuffles scored against random labels: 0.492 ± 0.005.

   **Follow-up with independent seeds (23 Oct, `steering/check_floor_bias.py`, `results/read/floor_bias_check.json`).** The same isolated case, with 10 plants, each a different random direction, and 20 shuffles per plant. Every plant, its shuffles and its control were drawn from separate streams spawned from one `SeedSequence`. Across plants the floor averages **0.495 ± 0.020**: per-plant means range from 0.377 to 0.569, and 4 of 10 sit above 0.5. The random-label control is 0.489 ± 0.007. So the 0.54 was particular to that one plant, not a general upward bias. For a **fixed** structured label, though, the floor's mean can sit well off 0.5 in either direction, by up to about 0.12 here, far more than its own shuffle SE of about 0.015. That is what the adopted B1 rule handles: the test floor is compared with the validation floor on the same real labels, not with 0.5.

   So a probe trained on permuted labels scores above chance against labels that are a structured function of the states, with no leak, and real labels are such a function. Week 4 B1's rule, "stop if the floor is above chance", could then fire on a clean pipeline. A comparison that would not: read the test floor against week 3 C2's validation floor, same procedure, rather than against 0.5. A train–test leak shows as test well above validation. **Adopted by the team on 23 Oct:** week 3 C2 runs the floor on validation with random placeholder labels (the pipeline check, must cover 0.5) and with real labels (the reference); week 4 B1 stops if the validation floor lies below the test floor's interval. See the spec's "The floor's two runs and the B1 rule".
7. **Worker processes against in-process fits, measured.** Three real configs, A_prompt L8 mean-pooled, A_peek L17 mean-to-K and A_steer L24: 6 workers 38 s, in-process with BLAS threads 77 s. The pool stays. The stalls came from memory pressure, other apps holding about 7 GB, and from sleep, not from the pool itself. **Fix:** `run_read --jobs` now defaults to 6, which ran cleanly; -1 still uses every core.

## For the next long run

- Plug the laptop in, and keep it awake: `powercfg /change standby-timeout-ac 0`, and `standby-timeout-dc 0` if it may be unplugged. Set both back afterwards.
- Close Chrome and other heavy apps; about 7 GB free is enough for 6 workers.
- Expect about 1 hour per validation run with the 20-shuffle floor: about 190 fits at 6–10 s, then about 3 minutes of bootstrap.
