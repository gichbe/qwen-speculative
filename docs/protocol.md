# Evaluation protocol

Written 2026-12-01, before any draft was trained on the new data or scored on `eval`. Changes after scoring are reported as deviations.

## Question

Does distilling Qwen2.5-0.5B-Instruct on Qwen2.5-1.5B-Instruct's own greedy outputs make it a better draft for lossless greedy speculative decoding, on real user prompts it has never seen?

## Data

- `specdec prompts` (seed 0): first user turns of English, non-toxic WildChat conversations (15 to 1,000 characters, no non-Latin script), scanning the first 150,000 conversations. Split by a hash of the normalised prompt text (5% eval, 5% dev, 90% train), so identical prompts never cross splits. 2,000 train, 150 dev, 300 eval prompts.
- Target completions: Qwen2.5-1.5B-Instruct, float32, greedy, up to 128 new tokens, chat template with the default system prompt (`specdec teacher`).

## Drafts compared

| Name | Definition |
|---|---|
| `original` (baseline) | Qwen2.5-0.5B-Instruct as released |
| `legacy` | `~/Downloads/qwen_draft_distilled`: earlier LoRA (q,v; r=8) on 24 hand-written prompts, 64-token completions |
| `distilled` | LoRA (all linear layers, r=16), trained on the 2,000 train completions; epoch chosen by dev tokens-per-round at k=4 |

## Metrics

- Primary: **tokens per target round** at k=4 (tokens emitted per target forward pass; 1.0 = no gain). Exact for greedy verification, computed from one forward pass of each model over prompt + target completion (`specdec/acceptance.py`, checked against real decoding in `tests/`).
- Secondary: tokens per round at k=2 and 6; acceptance rate (a lower bound); estimated speedup = tokens per round / (1 + k x draft/target step-time ratio).
- 95% bootstrap intervals over prompts (2,000 resamples, seed 0); paired differences against `original`.
- Wall-clock check on the first 40 eval prompts (`specdec bench`, k=4, float32, MPS): real speculative decoding vs cached greedy; every output must be token-identical to greedy.

## Decision rules

1. **H1** `distilled` beats `original`: supported if the 95% CI of the paired difference in tokens per round at k=4 lies above 0.
2. **H2** `distilled` beats `legacy` on the same criterion.
3. **Lossless**: all wall-clock outputs identical to greedy; any mismatch is reported and investigated.

`eval` is scored once. A null or negative result is reported as is.

## Deviation (2026-12-03, before `eval` was scored)

The first teacher run (2026-12-01) used Qwen's `generation_config`, which sets `repetition_penalty=1.1`, so stored completions were not pure greedy: 142/150 dev prompts disagreed with the target's argmax somewhere, and metrics were computed only up to that point. `teacher.py` now forces `repetition_penalty=1.0` (test: `test_teacher_output_is_pure_greedy`). All completions were regenerated (0/150 dev inconsistencies afterwards), the draft was retrained with unchanged hyperparameters (`runs/distilled_greedy`), and the epoch re-selected on dev. Old files are kept in `data/rp1.1/`, `runs/distilled/`, `runs/dev_selection.json`. `eval` had not been scored at any point.

## Deviation (2026-12-05, before `eval` was scored): draft development on dev

With pure-greedy data the original LoRA recipe (lr 2e-4) overfit after one epoch (dev k=4: 3.03 vs original 3.00, CI touching 0). Before touching `eval`, these variants were compared on dev only (k=4 tokens per round): lr 5e-5 on 2k (3.056), lr 5e-5 on 8k (6,000 extra train-bucket prompts, `scripts/extra_train_prompts.py`; 3.057), and KL distillation on the target's top-32 log-probabilities (`specdec/kd.py`, 8k, lr 5e-5; 3.068). `train.py` now skips transient non-finite MPS steps (max 10; 1 skipped in each 8k run). The `distilled` draft scored on `eval` is **`runs/distilled_8k_kd_lr5e-5/epoch1`**, the best on dev. Dev was used for five configurations, so dev differences are mildly optimistic; `eval` is unaffected.

## Results (eval scored once, 2026-12-05)

300 eval prompts, 0 inconsistent for every draft. Tokens per target round, 95% bootstrap CI (`runs/eval_final.json`):

| Draft | k=2 | k=4 | k=6 | position match |
|---|---|---|---|---|
| original | 2.313 [2.290, 2.335] | 3.049 [2.998, 3.101] | 3.470 [3.394, 3.547] | 0.765 |
| legacy | 2.176 | 2.748 | 3.035 | 0.714 |
| distilled (KD, 8k, epoch1) | 2.341 [2.318, 2.363] | **3.110** [3.056, 3.162] | 3.565 [3.486, 3.648] | 0.776 |

- **H1 supported**: distilled - original at k=4 = +0.040 to +0.081 (about +2%); also positive at k=2 and k=6.
- **H2 supported**: legacy is worse than the original draft at every k (k=4: -0.33 to -0.27), so distilled beats legacy.
- **Lossless**: 40/40 wall-clock outputs identical to greedy (`runs/bench_final.json`).
- **Wall clock (k=4, float32, MPS, 40 prompts)**: speculative decoding is *slower* than plain greedy: 0.70x with the original draft, 0.74x with distilled (distilled is ~5% faster than original). The 0.5B draft costs 0.59 target steps per step here, which caps any speedup; the estimate exceeds 1x only at k=2 (1.07x distilled, not measured).

### Post-hoc: lookahead k on dev (2026-12-05, exploratory)

Wall-clock speedup vs plain greedy, 40 dev prompts, float32, MPS, all outputs identical (`runs/bench_dev_k{1,2,3}.json`):

| k | original | distilled |
|---|---|---|
| 1 | 0.67x | 0.66x |
| 2 | 0.64x | 0.83x |
| 3 | 0.73x | 0.76x |

No lookahead gives a real speedup on this machine (the k=2 estimate of 1.07x ignores per-round overhead), so no k was confirmed on `eval`. Timings vary by ~±10% between runs (compare original vs distilled at k=2 with almost equal tokens per round). Speculative decoding needs a much cheaper draft relative to the target than 0.5B vs 1.5B on MPS.

### Post-hoc: bigger target probe (2026-12-05, exploratory, 20 dev prompts)

`scripts/probe_target.py Qwen/Qwen2.5-3B-Instruct float16 20` (`runs/probe_Qwen2.5-3B-Instruct_float16.json`): plain greedy runs at 21 tok/s, almost as fast as the 1.5B in float32 (23 tok/s), and one cached 0.5B draft step costs 0.7-1.1 target steps. Speculative decoding was 0.61-0.68x of greedy at k=2-4. With HF eager PyTorch on MPS, batch-1 decoding is bound by per-layer kernel-launch overhead (0.5B/1.5B/3B have 24/28/36 layers), not by parameter count, so a smaller draft is barely cheaper. In float16, only 13/20 speculative outputs matched greedy (single-token vs multi-token verification kernels round differently), so float16 is not lossless here. A full 3B run was therefore not started.

### Post-hoc: MLX runtime (2026-12-05, exploratory, 40 dev prompts)

`scripts/mlx_bench.py` (mlx-lm 0.32.2, bf16, separate `.venv-mlx`; distilled LoRA merged into `runs/merged_distilled_0.5b`); results `runs/mlx_bench_dev.json`. Other apps were open during the run, so timings carry some noise.

| Target (greedy tok/s) | Draft | k=2 | k=3 | k=4 | identical to greedy |
|---|---|---|---|---|---|
| Qwen2.5-1.5B bf16 (52.6) | original | 0.68x | 0.73x | 0.75x | 20/40 |
| | distilled | 0.69x | 0.75x | 0.78x | 20/40 |
| Qwen2.5-7B 4-bit (39.3) | original | 0.86x | 0.86x | 0.87x | 36-37/40 |
| | distilled | 0.86x | 0.90x | 0.90x | 36-38/40 |

MLX doubles plain decoding speed versus PyTorch/MPS, but speculative decoding is still slower than greedy for every pair. The distilled draft is consistently a little faster than the original (also with the 7B target it was not trained for). Mismatches are bf16 near-ties, not a decoding bug: on 12 prompts, MLX bf16 greedy itself differed from the float32 reference on 6, and the speculative/greedy divergences start mid-sequence (positions 2-117).

## Conclusion

Distillation gives a measurably better draft (+2% tokens per round on `eval`, H1 and H2 supported, lossless in float32). On this M2 Pro with 16 GB, no tested runtime/target combination (PyTorch MPS 1.5B/3B, MLX 1.5B and 7B 4-bit) turns that into a wall-clock speedup.
