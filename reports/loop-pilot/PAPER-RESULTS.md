# Paper results summary (JevK5 loop retrofit, 2B to 9B, two task families)

*Compiled 2026-12-01, updated 2026-12-02. Measured results only, with their status. Source reports are linked; the full log is `docs/PROGRESS.md`.*

## Setup in one paragraph

JevK5 (Qwen3.5-4B hybrid Gated DeltaNet / attention, decision-trained, answers in one forward pass) gets a LoRA loop over blocks 9 to 12, which is exactly one 3:1 hybrid unit. A per-channel gate starting at zero makes the model start exactly at JevK5. Arms, all trained on depths 1 to 3 of a transitive-comparison task and tested on depths 4 to 6:
- **S1**, a one-pass LoRA fine-tune;
- **S1R64**, the same with 4 times the adapter parameters;
- **RT**, the shared gated loop trained at 4 passes;
- **UG4**, four separate rank-16 per-pass adapters;
- **UP4**, four rank-4 adapters (same parameters as RT).

Learning rate 3e-4 for every arm, confirmed by a pre-registered check against 1e-4.

## Confirmatory results (pre-registered, held-out tests, depths 4 to 6)

| Claim | Final test 1 (3 seeds, 99%) | Final test 2 (5 seeds, 99.29%) |
|---|---:|---:|
| RT K=4 minus S1 | +5.0 [+2.4, +7.7] | +5.8 [+3.4, +8.0] |
| UG4 minus S1 | +9.7 [+7.1, +12.3] | +8.7 [+6.3, +10.9] |
| UG4 minus RT K=4 | +4.7 [+2.4, +7.0] | +2.9 [+0.9, +4.9], not every seed |
| RT K=8 minus RT K=4 | +3.8 [+2.3, +5.3] | +4.4 [+3.0, +5.8] |
| UP4 minus RT K=4 | -2.9 [-5.3, -0.5], not every seed | -3.7 [-5.8, -1.7], not every seed |
| UG4 minus S1R64 | | +8.5 [+6.2, +10.8] |
| RT K=8 minus S1R64 | | +10.0 [+7.3, +12.5] |

- **Capacity is not the explanation.** S1R64 (59.5%) equals S1 (59.3%) on final test 2. The shared loop at 8 passes, with a quarter of S1R64's adapter parameters, beats it by 10 pp.
- **Dense distractors, no endpoint cue** (final-context, depth 4 with 24 off-path premises, 3 seeds, 98.33%):

  | Comparison | Pooled (pp) [98.33%] |
  |---|---:|
  | RT K=4 minus S1 | +9.0 [+5.3, +12.9] |
  | UG4 minus S1 | +12.1 [+8.2, +16.1] |
  | RT K=8 minus RT K=4 | +3.2 [+1.0, +5.4] |

  The dev-context replication of the first claim gives +11.7.
- Reports: `final-confirmation/`, `final2-confirmation/`, `dense-context-final/`, `dense-context-dev/`.

## Test-time effort (dev, secondary)

- **Accuracy by number of loops K**, RT trained at K=4, depths 4 to 6:

  | K | 1 | 2 | 4 | 8 | 12 | 16 |
  |---|---:|---:|---:|---:|---:|---:|
  | Accuracy (%) | 63.3 | 64.8 | 68.5 | 70.3 | 68.8 | 55.6 |

  The useful window peaks near twice the trained count and collapses at 16 (overthinking), including on easy questions.
- **Measured cost on one A100:**
  - 0.018 s per question at K=1 and 0.036 s at K=8;
  - peak memory flat at 9.3 GB for every K.
- Report: `ksweep/`.

## Mechanism (exploratory, dev, 3 seeds)

- **Pass convergence.** The share of questions that settle only after the first pass is 1, 0, 5, 14, 18, 16% at depths 1 to 6. Their mean settling K is 4.8, 5.0, 6.2, 7.4 at depths 3 to 6.
- **The answer appears at layer 16** (the first attention block after the loop region) in every arm and seed. It is never linearly readable inside the region, at any pass.
- **No linear chain-position code:** R^2 is under 0.01 everywhere. The ordinal-geometry hypothesis is not supported in linear form.
- **Steering along the probed direction is weak and inconsistent.**
- **UG4 pass ablation:** every extra pass contributes 0.5 to 5 pp at depths 4 to 6.
- Reports: `mechanism/`, `pass-convergence/`.

## Development history (for the methods and appendix)

- **Pilot:** the zero-initialized gate stayed closed at the base learning rate. That is the same failure as LEV's Qwen3.5-0.8B retrofit attempt. A separate gate learning rate (1e-2) fixed it.
- **Other development results:**
  - looping the attention block alone (L1) hurt;
  - training with a random number of passes (RK) did not help;
  - RT trained at 4 passes is not detectably better than RG trained at 2.
- **Background (Part 1):**
  - The depth-curve collapse is confounded by an endpoint-role shortcut.
  - The depth × context factorial and the all-layer patching are exploratory localization; question names peak around layer 12 at 1 to 2 hops.

## Longer chains and loop placement (dev, secondary, 3 seeds)

- **Longer chains:** 48-entity chains, depths 1 to 12. Depths 7 to 12 are at chance for every arm and every K. At depths 4 to 6, RT K=8 minus S1 is +6.1 [+2.2, +9.9]. The loop extends reach by about one to two hops beyond training, not to arbitrary depth. Claims for the sealed final-long split are fixed in `docs/PROGRESS.md`. Report: `long-chains-dev/`.
- **Hybrid-unit alignment:** looping blocks 11 to 14 (same block types, but straddling two Gated DeltaNet / attention units) is worse than blocks 9 to 12 (exactly one unit):

  | Loops | X4 minus L4 (pp) [95%] |
  |---|---:|
  | K=4 | -4.3 [-7.3, -1.3] |
  | K=8 | -6.4 [-9.4, -3.6] |

  Every seed is negative. The misaligned loop also gains nothing from extra passes. Report: `region-alignment/`.

## Scale replication on JevK5-2B and JevK5-9B (pre-registered, held-out final split)

The same recipe, unchanged, on the 2B and 9B members of the JevK5 family (`alibiserikbay/JevK5-2B`, `alibiserikbay/JevK5-9B`). Both keep the 3:1 hybrid pattern, so blocks 9 to 12 are again exactly one unit. Learning rates were picked per model and arm on one seed (3e-4 against 1e-4); every arm chose 3e-4. Three seeds per model, depths 4 to 6, 98.33% intervals (Bonferroni over the three claims of each model).

| Claim | JevK5-2B | JevK5 4B (final test 1 / 2) | JevK5-9B |
|---|---:|---:|---:|
| C1 RT K=4 minus S1 | +6.3 [+3.6, +8.9] | +5.0 / +5.8 | +3.7 [+1.5, +5.9] |
| C2 UG4 minus S1 | +0.7 [-1.9, +3.3], not detected | +9.7 / +8.7 | +6.8 [+4.5, +9.1] |
| C3 RT K=8 minus RT K=4 | +2.3 [+1.0, +3.5] | +3.8 / +4.4 | +2.4 [+1.1, +3.8] |

| Accuracy, depths 4 to 6 (%) | B0 | S1 | RT K=4 | RT K=8 | UG4 |
|---|---:|---:|---:|---:|---:|
| JevK5-2B | 49.1 | 49.8 | 56.0 | 58.3 | 50.5 |
| JevK5-9B | 51.0 | 61.0 | 64.8 | 67.2 | 67.8 |

- The shared loop beats the one-pass fine-tune, and 8 passes beat 4, at every size.
- UG4 fails to replicate at 2B, where it underfits even the trained depths (72.6% at depths 1 to 3 against S1's 80.8%).
- The 9B one-pass baseline (61.0%) is no better than the 4B's (60.5%) on the same questions: size alone does not solve depths 4 to 6.
- Reports: `scale-2b/`, `scale-9b/`.

## Base Qwen3.5-4B without JevK5's training (dev, secondary, 3 seeds)

The same recipe on the untuned base model, on the identical questions and batch order:

| Comparison, depths 4 to 6 | Pooled (pp) [95%] |
|---|---:|
| Qwen RT K=4 minus Qwen S1 | +6.3 [+3.8, +8.7] |
| JevK5 RT K=4 minus JevK5 S1 | +5.3 [+2.8, +7.7] |
| Difference of the two gains | +1.0 [-2.4, +4.4], not detected |
| Qwen UG4 minus Qwen S1 | +4.4 [+1.9, +6.9] |
| Qwen RT K=8 minus Qwen RT K=4 | +1.7 [+0.4, +3.0] |

JevK5's reasoning training raises the starting level (S1 63.2% against 59.0%) but not the size of the loop gain. A learning-rate check on Qwen also selected 3e-4 for every arm. Report: `base-qwen/`.

## Second task family: multi-hop deduction (pre-registered, held-out final split)

ProntoQA-style rule chains ("Every X is a Y", "Every Y is not P"), with property P attached to both of two category chains with opposite polarity, so the answer needs the correct chain followed for d hops. Same model (JevK5 4B), recipe, arms and region (blocks 9 to 12); trained on depths 1 to 3, tested on depths 4 to 6 with unseen vocabulary. Learning rates picked on one seed: 3e-4 for every arm. Three seeds, 98.33% intervals (Bonferroni over three claims).

| Claim | Pooled (pp) [98.33%] | Per seed | Verdict |
|---|---:|---|---|
| D1 RT K=4 minus S1 | +10.9 [+8.6, +13.3] | +4.3, +17.6, +10.8 | X better |
| D2 UG4 minus S1 | +11.1 [+8.8, +13.5] | +11.9, +18.6, +3.0 | X better |
| D3 RT K=8 minus RT K=4 | +4.9 [+3.6, +6.3] | +5.1, +2.1, +7.6 | X better |

| Accuracy (%) | B0 | S1 | RT K=4 | RT K=8 | UG4 |
|---|---:|---:|---:|---:|---:|
| Depths 1 to 3 | 53.6 | 97.5 | 99.2 | 99.6 | 99.2 |
| Depths 4 to 6 | 49.4 | 69.1 | 80.0 | 85.0 | 80.3 |

- The pre-registered generalization rule (D1 and D3 both X better) is met. The loop gain is larger here than on the comparison task.
- **Loop placement (dev, secondary, one seed):** looping blocks 5 to 8 or 13 to 16 instead of 9 to 12 shows no detectable difference (-1.2 [-4.5, +2.0] and -2.7 [-5.7, +0.3], 95%). With the alignment result above, any single aligned hybrid unit appears to work.
- **Answer readout (dev, secondary, one seed):** the untrained model never makes the answer linearly readable; after one-pass fine-tuning it appears at block 18 (deduction) and block 16 (comparison), after the loop region in both.
- Report: `deduction/`.

## Negative and limiting results

- **Longer chains, held-out (pre-registered, 3 seeds, 97.5%):** on 48-entity chains, RT K=8 minus S1 is +3.8 [-0.4, +8.2] at depths 4 to 6 (positive on every seed, but not confirmed) and -2.2 [-5.2, +0.8] at depths 7 to 12, where every arm is near chance. Report: `long-chains-final/`.
- **General ability (JevBench, 231 public items, secondary):** all items, seed mean: untrained 87.0%, S1 82.0%, RT K=4 82.7%, UG4 83.5%, UP4 85.3%, S1R64 73.4%. Fine-tuning on the narrow task costs about 3 to 5 points (7 to 10 on the hard tier), but every loop arm is at or above S1 (RT K=4 minus S1 +0.7 [-1.0, +2.7]), so the loss comes from fine-tuning, not from looping. Report: `jevbench/`.

## Not done

- Loop placement and the readout were checked on one seed on dev only.
- The deduction task was run on the 4B only (not at 2B or 9B, and not on base Qwen).
