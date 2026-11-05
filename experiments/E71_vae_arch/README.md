# E71 — VAE architecture sweep: no gain. The representation is the ceiling.

**Verdict: NEGATIVE. 14 architectures, leave-one-day-out: 1 win, 3 losses, mean
Δ −0.0007.** · 2026-10-05

The VAE is the best single arm, so its architecture was the most promising untested
lever. `hidden=64, latent=16` had never been tuned — they were the first values
written down. The VAE trains in ~1.6s, which made a 14-architecture sweep
affordable.

**Leave-one-day-out** was used, not in-sample selection: days are different attack
populations, and CIC-IDS2017 confounds family with day (E67), so holding out a day
is the only split that tests transfer.

## In-sample, mean over families per day

| arch | tues | wedn | thur | frid | **ALL** |
|---|---|---|---|---|---|
| h16_l16 | 0.9737 | 0.9267 | 0.9346 | 0.9460 | **0.9453** |
| h64_l8 | 0.9749 | 0.9211 | 0.9335 | 0.9472 | 0.9442 |
| h256_l8 | 0.9768 | 0.9234 | 0.9335 | 0.9419 | 0.9439 |
| h512_l8 | 0.9770 | 0.9170 | 0.9369 | 0.9441 | 0.9438 |
| **h64_l16 ← incumbent** | 0.9755 | 0.9169 | 0.9354 | 0.9464 | **0.9436** |
| h16_l32 | 0.9733 | 0.9240 | 0.9244 | 0.9486 | 0.9426 |
| … | | | | | |
| h32_l2 | 0.9609 | 0.8821 | 0.9421 | 0.9364 | 0.9304 |

## Held-out

| Held day | Picked | Rule | Incumbent | Δ |
|---|---|---|---|---|
| Tuesday | h16_l16 | 0.9737 | 0.9755 | −0.0018 |
| Wednesday | h512_l8 | 0.9170 | 0.9169 | +0.0001 |
| Thursday | h16_l16 | 0.9346 | 0.9354 | −0.0008 |
| Friday | h16_l16 | 0.9460 | 0.9464 | −0.0004 |

**1 win, 3 losses, mean −0.0007. Two distinct picks. NOT established.**

## What we understood

**The top five architectures span 0.0017 — that is noise.** The whole 14-point
range spans 0.9304 to 0.9453, and the incumbent sits 0.0017 off the best. There is
no capacity cliff and no sweet spot; the encoder is **insensitive** to size across
a 32× range in hidden units and a 16× range in latent dimension.

**β was the only real lever, and E66 already found it.** The genuine interior
optimum in this whole line of work is β = 0.1 (E66), and E69/E70 showed how to fuse
it. Architecture is not a lever.

**This is consistent with the two earlier representation findings.**
[E57](../E57_representation_audit/) found the network-pillar representation lever
was already pulled, and [E52](../E52_edge_head/) found the bottleneck is the node
representation rather than the readout. E71 is the same result at the VAE: **the
19-feature host aggregate caps the model, so a bigger encoder has nothing extra to
learn.** Buying more capacity cannot help; changing what is measured can.

## Limitations

- Same harness caveat as E68–E70: **not the archive's numbers.** v2 19-feature
  node-level, pooled per day. None of these are comparable to E43's band.
- Grid is 14 hand-picked points, not exhaustive; irregular architectures were not
  tried.
- 3 seeds. Per-family bands are wide (1–6 attacker hosts per family).
- β fixed at 0.1 from E66; architecture and β were not swept jointly.
- Monday-only training. A supervised VAE variant was not tried.

## Files

- `exp_e71_vae_arch.py` / `exp_e71_vae_arch.json` / `exp_e71b_lodo.json`
- Bug fixed: `wins`/`losses` were numpy int64 and crashed the JSON write at the
  end of the run, losing the LOFO file entirely.
- Follows [E70](../E70_weighted_fusion/) ← [E69](../E69_three_arm_fusion/)