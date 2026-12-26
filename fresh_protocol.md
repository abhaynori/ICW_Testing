# Fresh Qwen2.5-7B hybrid pilot

The student begins at the stock Qwen2.5-7B-Instruct revision a09a35458c702b33eeacc393d103063234e8bc28. The archived parent supplies marked teacher replies. No marked weights initialize the student. The 86 natural-stop SFT examples and 32 GRPO prompts match the prior short pilot. Replay uses the original, often longer, marked bank. Confirm that all evaluation prompts are disjoint from training by exact query. Development data have already been inspected.

## Prespecified comparisons

Run 12 SFT and eight GRPO steps. The two seed-42 engineering jobs are dual and graded. Verify code and data hashes, finite gradients, expected schedules, four completions per question and all three stage evaluations before additional runs. Check whether exact-key counts and mean KGW z increase from the unchanged base on the 64 open development draws. Inspect the observed task groups and exact JSON counts. A weak or missing clean signal warrants diagnosis before a large robustness sweep. The pilot has no independent confirmation claim.

| Arm | Structured feedback | Replay | Simulated attacks |
|---|---|---|---|
| binary | Exact | None | 0 |
| partial | Graded | None | 0 |
| graded | Graded and tied-failure correction | None | 0 |
| low | Same as graded | 2 acrostic CE events | 2 |
| high | Same as graded | 8 acrostic CE events | 8 |
| direct | Same as graded | 8 dual events | 0 |
| dual | Same as graded | 8 dual events | 8 |

The default array launches only the two engineering arms. Full indices 0–6 and 7–13 represent seeds 42 and 137 respectively in the order dual, graded, direct, high, low, partial, binary. Reusing pilot seeds makes follow-up evidence developmental. Each arm independently measures the unmodified student, post-SFT and post-GRPO. Strict task correctness remains binary at evaluation. Use the same questions and sampling seeds across all stages. Raw open-set p-value counts are descriptive only.

All arms keep the bounded open-prompt hybrid reward, verified stop loss, unscaled group-centered GRPO and clean KL anchor at RL steps 4 and 8. Only exact successes earn 1. Invalid JSON shape earns zero. A valid but incorrect ranking of distinct input names earns 0.25 times the sum of the correct-position and correct-set fractions. A valid but incorrect lookup earns 0.5 times the fraction of correct fields. In correction arms, a tied unsuccessful group contributes a separate teacher-forced loss on one canonical answer including EOS. Sum the per-answer mean CE over eligible prompts, multiply by 0.05 and divide by all four prompts in that update. Apply after GRPO accumulation and before retention and rehearsal. Compare binary against partial for the graded score, then partial against graded for the correction.

Low uses SFT 11 and RL 8. High, direct and dual add SFT 3, 6, 9 and RL 2, 4, 6. The shared events retain their bank indices. This varies the amount and timing of supervision together. Each simulated event fits 64 steps on a fresh rank-16 adapter using four records per step. Rehearsal treats that fitted adapter as fixed. Direct uses the same dual objective with a fresh zero-update adapter. Rehearsal uses two replies per event. Average CE on six marked next-token positions per reply. For KGW take the first occurrence of each distinct within-reply pair, exclude the prompt boundary, end markers, special tokens and padded vocabulary, then average negative log green probability within reply and across replies. This is a differentiable surrogate under teacher forcing. It does not optimize free-generation detection directly.

Normalize the CE and KGW gradients separately, sum, then rescale the vector to half the current gradient norm. Record component norms, cosine, realized scale, and final pre-clipping norm. This fixes the relative norm at a given update. It does not equalize actual parameter changes. Compare high against low for additional rehearsal, dual against high for reallocating the gradient between channels, and dual against direct for the effect of simulation.

## Downstream plan

If clean acquisition is credible, measure strict IFEval and native-stop held-out Alpaca robustness at 0, 25, 50, 100, 250, 500 and 1,000 steps for the same two seeds. Calibrate the response-level minimum detector p-value separately by seed, domain and step on 200 matched updated unmarked replies, test on another 200 per domain and report each channel separately. Primary comparison is dual versus direct at 1,000 steps. Report differences and actual unmarked rates within each seed. A useful positive result should beat direct and the unmarked rate by at least five percentage points each in both seeds, with strict IFEval at least 60% before and after. Report all arms, including failures. No model-level false-positive claim. Earlier checkpoints only diagnose early erosion.
