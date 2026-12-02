# JevK5 depth and composition study

A preliminary mechanistic-interpretability study of JevK5 v0.3, an open decision-tuned model based on Qwen3.5-4B, and its base-model comparison. We measure performance on synthetic transitive questions with one to six linked facts, then use activation patching to test whether selected internal states causally move answers between matched prompts.

## Part II: retrofitting a test-time loop (December 2026)

We add a LoRA loop to JevK5 over blocks 9 to 12, which form exactly one Gated DeltaNet / attention hybrid unit. A per-channel gate starts at zero, so the retrofitted model starts out identical to JevK5. Every model is trained only on 1 to 3 hop questions and tested on 4 to 6 hops. Claims were fixed before each held-out test was opened. The main study is on JevK5 (4B); the recipe is then repeated unchanged on JevK5-2B, JevK5-9B and the untuned base Qwen3.5-4B. A second task family, multi-hop deduction, repeats the main claims on JevK5 (4B).

**The arms:**
- **S1:** a one-pass LoRA fine-tune.
- **S1R64:** S1 with four times the adapter parameters.
- **RT:** the shared looped adapter.
- **UG4:** four separate per-pass adapters.
- **UP4:** four smaller per-pass adapters, with the same parameter count as RT.

**Results on held-out tests, 4 to 6 hops:**

| Comparison | Final test 1 (3 seeds, 99%) | Final test 2 (5 seeds, 99.3%) |
|---|---:|---:|
| Shared loop, 4 passes, minus one-pass fine-tune | +5.0 [+2.4, +7.7] | +5.8 [+3.4, +8.0] |
| Shared loop, 8 passes, minus 4 passes | +3.8 [+2.3, +5.3] | +4.4 [+3.0, +5.8] |
| Four separate per-pass adapters (UG4) minus one-pass | +9.7 [+7.1, +12.3] | +8.7 [+6.3, +10.9] |
| UG4 minus a one-pass adapter with the same parameters (S1R64) | | +8.5 [+6.2, +10.8] |
| Shared loop, 8 passes, minus S1R64 (4x its parameters) | | +10.0 [+7.3, +12.5] |

- **Extra capacity alone does nothing.** S1R64 scores the same as S1. The gains come from extra depth at test time.
- **The gain survives dense distractors with no shortcut cue:** +9.0 pp on a held-out test.
- **Extra loops have a limited useful range.** Accuracy peaks near twice the trained number of passes and collapses at 16.
- **The loop has to line up with a hybrid unit.** A loop that straddles two units loses 4 to 6 pp.
- **Reach is limited.** On longer chains, the gain stops at about two hops beyond training.
- **Probing.** Deeper questions settle after more loops. The answer becomes linearly readable at layer 16 in every model. We found no linear chain-position code.

**Replication across sizes and base models (held-out tests, 4 to 6 hops, 98.33%):**

| Comparison | JevK5-2B | JevK5 (4B) | JevK5-9B |
|---|---:|---:|---:|
| Shared loop, 4 passes, minus one-pass fine-tune | +6.3 [+3.6, +8.9] | +5.0 / +5.8 | +3.7 [+1.5, +5.9] |
| Shared loop, 8 passes, minus 4 passes | +2.3 [+1.0, +3.5] | +3.8 / +4.4 | +2.4 [+1.1, +3.8] |
| UG4 minus one-pass | +0.7 [-1.9, +3.3] | +9.7 / +8.7 | +6.8 [+4.5, +9.1] |

- **The shared loop and the extra-passes gain replicate at every size.** UG4 does not help at 2B, where it underfits even the training depths. The 9B one-pass baseline is no better than the 4B's, so size alone does not solve the deeper questions.
- **The gain does not come from JevK5's reasoning training.** On the untuned base Qwen3.5-4B (dev split) the loop gains +6.3 pp against +5.3 on JevK5; the difference, +1.0 [-2.4, +4.4], is not detectable.

**Second task family: multi-hop deduction (JevK5 4B, held-out test, 4 to 6 hops, 3 seeds, 98.33%):**

ProntoQA-style rule chains with a conflicting property on a second chain, trained on 1 to 3 hops and tested on 4 to 6 hops with unseen vocabulary.

| Comparison | Pooled (pp) |
|---|---:|
| Shared loop, 4 passes, minus one-pass fine-tune | +10.9 [+8.6, +13.3] |
| UG4 minus one-pass | +11.1 [+8.8, +13.5] |
| Shared loop, 8 passes, minus 4 passes | +4.9 [+3.6, +6.3] |

- **All three pre-registered claims hold on the second task.** Accuracy at 4 to 6 hops: one-pass 69.1%, shared loop 80.0% at 4 passes and 85.0% at 8.
- **Placement within the network matters less than alignment (dev, one seed).** Looping blocks 5 to 8 or 13 to 16 instead of 9 to 12 makes no detectable difference.
- **The answer is written after the loop region (dev, one seed).** After one-pass fine-tuning it becomes linearly readable at block 18 on deduction and block 16 on comparison; in the untrained model it is never readable.

**Negative and limiting results:**
- **Longer chains, held-out:** on 48-entity chains the 8-pass loop minus one-pass is +3.8 [-0.4, +8.2] at 4 to 6 hops (pre-registered, not confirmed) and near chance for every model at 7 to 12 hops.
- **General ability (JevBench public items):** fine-tuning on the task costs 3 to 5 points overall, but every loop model is at or above the one-pass fine-tune, so the cost comes from the fine-tuning, not the loop.

Full summary: [reports/loop-pilot/PAPER-RESULTS.md](reports/loop-pilot/PAPER-RESULTS.md). Per-experiment reports are under [reports/loop-pilot/](reports/loop-pilot/). The code is `src/jevprobe/looped.py`, `loop_training.py` and `loop_runtime.py`, plus `scripts/train_loop.py`, `scripts/evaluate_loop.py`, the report scripts, and the pod scripts `scripts/run_loop_scale.sh`, `scripts/run_loop_base.sh` and `scripts/run_loop_task.sh`. The deduction generator is `src/jevprobe/data/deduction.py`.

## Part I: completed follow-ups

The [Part I article](https://msaadasad.com/writing/looped-system-1-models) brings the completed behavioral and patching experiments together. Part II, the looped retrofit below, builds on them.

- **Depth by context:** 9,600 evaluations, spanning depths 1 to 4 and 0/4/12/24 off-path premises in both checkpoints. Both models score 100% on clean one-hop lookup, versus 75% for JevK5 and 74% for Qwen with 24 off-path facts. Clean deeper chains expose an endpoint-role shortcut, so high reduced-context accuracy is not proof of multi-hop composition. [Report, paired contrasts and shortcut audit](reports/context-factorial/REPORT.md).
- **All 32 layers:** 48,640 primary patches across both checkpoints, five position groups where applicable, and a fresh 40-pair-per-depth cohort. Layer 12 gives the largest mean question-name effect at one and two hops in both models. At two hops the source-answer logit-margin changes are +0.825 for JevK5 and +0.328 for Qwen. These locate answer-sensitive states; they do not identify the composition mechanism. [Methods, effects and controls](reports/2026-10-18-all-layer-patching.md).
- **Checkpoint comparison:** in the original 25-premise two-hop task, JevK5 answers 218/300 correctly versus 181/300 for Qwen, a 12.3-percentage-point gap from the unrounded counts. It is an observed difference under this evaluation, not an isolated effect of training on relational composition.

## Original selected-layer study

On 300 balanced test questions per depth, both models are near 75% on one-hop questions and close to chance by three hops on a fixed 25-premise task. JevK5 scores 72.7% at two hops and Qwen3.5-4B scores 60.3%; the point estimates are close to chance at depths three through six.

![Accuracy by relation-chain length.](reports/figures/03-depth-performance.png)

In a 1,200-pair counterfactual patch study, layer-16 states at the two question-name positions shifted the answer toward the donor prompt at one and two hops. Layer-20 decision-position patches also shifted answers. Patching source-path bridge mentions or premise ends had little effect in the tested setup.

![Causal patching effects by layer and token position.](reports/figures/04-patch-effects.png)

These results show a behavioral drop on this task and answer-sensitive internal states. They do not identify a complete multi-hop computation, establish a general reasoning-depth ceiling, or show that a recurrent architecture would help. The counterfactual pairs change four premises and can differ in hop distance; patch results are position- and layer-specific, and intervals are pointwise without a multiplicity correction.

The full report, including uncertainty intervals, methods, and interpretation, is [here](reports/2026-10-11-depth-composition-results.md).

## Earlier one-hop observations

On the same 300 one-hop questions, JevK5 scored 100% with the answer-giving fact alone, 99.3% with five premises, 92.7% with thirteen, and 75% with all 25 premises. Premise count, total context length, and relevant-fact position vary together, so this is evidence of context sensitivity, not an isolated context-length effect.

On 100 fresh one-hop questions with 25 premises, a layer-16 patch at both question-name positions raised accuracy from 71% to 87% when the donor contained the correct fact. A reversed-fact donor yielded 50%; an unrelated-fact donor yielded 72%. This suggests fact-sensitive information at those positions affects answers; it does not identify the underlying computation.

## Reproduction

The package contains task generation, prompt rendering, model loading, scoring, hooks, and evaluation utilities. `scripts/compose_patch.py` runs the streaming six-depth patch study; `scripts/run_depth_composition.sh` resumes the behavior curves and patch study in tmux. `scripts/plot_depth_composition.py` renders charts from local aggregate run summaries.

Run data, datasets, activations, model weights, and local environment files are intentionally excluded. Reproducing the run requires the 25-premise test dataset and locally available pinned model revisions; GPU workflows are resource intensive. The committed report and figures contain aggregate results only. The local plotting script expects saved summaries under `runs/`.

## Scope

Results cover these model revisions and two synthetic task families (transitive comparison and multi-hop deduction). They do not establish what closed Jev models do internally, prove a symbolic intermediate representation, or support claims about recurrence beyond the looped retrofit reported above.

## Reproducing the follow-ups

Install the package with its development and plotting extras in a Python 3.11+ environment. The completed runs used the pinned revisions listed in the reports and already-cached model/tokenizer files. The shell launchers target Apple MPS, run in tmux, and hold a continuous macOS caffeinate assertion. tmux alone does not prevent system sleep. For another device, use the Python CLIs directly with their device option.

Generate the seed-0 E1 cohort before the context study:

```sh
python -m jevprobe.data.make_data --out data/e1 --seed 0 --test-per-d 300 --pairs-per-d 0
python scripts/make_context_factorial.py
# After caching both pinned model revisions, on an MPS machine:
bash scripts/run_context_factorial.sh
python scripts/report_context_factorial.py
```

The layer study prepares its own fresh cohort. After caching the pinned tokenizers and model revisions:

```sh
bash scripts/run_layer_followup.sh
# Only after both first-screen runs finish:
bash scripts/run_remaining_layers.sh
```

The second launcher validates the original results, evaluates the remaining 24 layers, then combines coverage of all 32. Resume the same launcher after interruption. Preparers and runners reject changed frozen provenance. Generated plans/results remain local and ignored by Git. The public source does not include the model weights or prompt-level outputs.

Run the lightweight checks with `python -m pytest`. Tests marked `model` are excluded by default and require explicit opt-in; they are not part of the publication checks.
