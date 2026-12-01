# Paper results summary (JevK5 loop retrofit, 4B)

*Compiled 2026-12-01. Measured results only, with their status. Source reports are linked; the plan is `docs/superpowers/specs/2026-12-01-paper-plan-design.md`; the full log is `docs/PROGRESS.md`.*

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

## Pending at time of writing

- Running next:
  - the final-long claims;
  - the JevBench general-ability check;
  - the same recipe on base Qwen3.5-4B.

  All three are pre-registered in `docs/PROGRESS.md`.
- **Not done:** a second task and a 9B replication.
