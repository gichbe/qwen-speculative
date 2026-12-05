# Distilling a draft model for speculative decoding (Qwen2.5 0.5B → 1.5B)

Can a small draft model become a better speculative-decoding partner if it is distilled on the target model's own outputs, and does that translate into real speed on a laptop?

This repository fine-tunes **Qwen2.5-0.5B-Instruct** (LoRA) to imitate **Qwen2.5-1.5B-Instruct** on real user prompts from WildChat and evaluates it as a draft for lossless greedy speculative decoding. The protocol was written before training ([docs/protocol.md](docs/protocol.md)), the held-out `eval` split was scored exactly once, and every deviation is recorded.

## Results

**The distilled draft is measurably better** (300 held-out prompts, tokens emitted per target forward pass, 95% bootstrap CI):

| Draft | k=2 | k=4 | k=6 |
|---|---|---|---|
| Original 0.5B | 2.313 | 3.049 [3.00, 3.10] | 3.470 |
| Legacy LoRA (24 hand-written prompts) | 2.176 | 2.748 | 3.035 |
| **Distilled (KL on top-32 teacher log-probs)** | **2.341** | **3.110** [3.06, 3.16] | **3.565** |

- H1 (distilled > original): supported, +0.040 to +0.081 tokens per round at k=4 (about +2%).
- H2 (distilled > legacy): supported. The legacy adapter was worse than no adapter.
- Lossless: 40/40 real speculative outputs identical to greedy (float32).

**Wall-clock speedup on an M2 Pro (16 GB): none.**

| Runtime / target | Greedy tok/s | Best speculative / greedy |
|---|---|---|
| PyTorch MPS, 1.5B fp32 | 23 | 0.83x (distilled, k=2) |
| PyTorch MPS, 3B fp16 | 21 | 0.68x |
| MLX, 1.5B bf16 | 53 | 0.78x (distilled, k=4) |
| MLX, 7B 4-bit | 39 | 0.90x (distilled, k=3) |

Batch-1 decoding on this hardware is dominated by per-layer overhead, not parameter count: the 24-layer 0.5B draft costs 0.6 to 1.1 steps of the 28/36-layer targets, so even a good draft cannot pay for itself. The distilled draft is consistently faster than the original, but not faster than plain greedy. In bf16/fp16, near-tied logits break exact identity between single-token and multi-token verification. See the protocol for details.

## What went wrong along the way (and was fixed before scoring `eval`)

1. **Non-greedy teacher data.** Qwen's `generation_config` sets `repetition_penalty=1.1`, so the first teacher completions were not the target's greedy outputs (142/150 dev prompts disagreed with the target's argmax). `teacher.py` now forces pure greedy; a test checks it.
2. **Overfitting.** On pure-greedy data the original recipe (lr 2e-4) peaked after one epoch. lr 5e-5 fixed it; 4x more data did not help further; KL distillation on soft targets helped slightly.
3. **Transient NaNs on MPS.** Training skips non-finite steps (at most 10, logged in `train_report.json`).

## Method

- **Prompts:** first user turns of English, non-toxic WildChat conversations, split by a hash of the normalised text (no prompt crosses splits): 2,000 (+6,000) train, 150 dev, 300 eval.
- **Teacher:** Qwen2.5-1.5B-Instruct, float32, greedy, up to 128 new tokens.
- **Draft training:** LoRA r=16 on all linear layers; loss is cross-entropy on the target's greedy tokens, or forward KL against the target's renormalised top-32 distribution (`specdec/kd.py`, 98.5% of probability mass).
- **Metric:** exact tokens per target round for greedy verification, computed from one forward pass of each model over prompt + target completion (`specdec/acceptance.py`), tested against real speculative decoding in `tests/`.

## Reproduce

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e . && pytest -q

specdec prompts --out data                     # WildChat prompts (needs `datasets`)
specdec teacher --prompts data/prompts_train.jsonl --out data/completions_train.jsonl
specdec teacher --prompts data/prompts_dev.jsonl   --out data/completions_dev.jsonl
specdec teacher --prompts data/prompts_eval.jsonl  --out data/completions_eval.jsonl
python scripts/extra_train_prompts.py 6000      # optional: more train prompts
specdec teacher-topk --completions data/completions_train_8k.jsonl --out data/kd_top32_train_8k.npz
specdec train --data data/completions_train_8k.jsonl --kd data/kd_top32_train_8k.npz \
  --out runs/distilled_8k_kd_lr5e-5 --epochs 2 --batch-size 8 --grad-accum 2 --lr 5e-5
specdec evaluate --completions data/completions_dev.jsonl --ks 4 --out runs/dev.json \
  --drafts original=original epoch1=runs/distilled_8k_kd_lr5e-5/epoch1
specdec bench --completions data/completions_eval.jsonl --k 4 --out runs/bench.json \
  --drafts original=original distilled=runs/distilled_8k_kd_lr5e-5/epoch1
```

MLX check (separate environment): `pip install mlx-lm peft`, then `python scripts/mlx_bench.py OUT.json 40 Qwen/Qwen2.5-1.5B-Instruct 2,3,4`.

Result JSONs from the reported runs are in `runs/`. Model weights and data are not included.

## Layout

- `specdec/`: prompts, teacher generation, top-k soft targets, LoRA training, acceptance simulation, evaluation, real decoding benchmark.
- `scripts/`: extra train prompts, bigger-target probe, MLX benchmark.
- `tests/`: simulation vs real decoding, loss correctness, teacher greedy check.
- `legacy/`: the earlier prototype and its 24 hand-written prompts.
- `docs/protocol.md`: pre-registered protocol, deviations, results.

## Data

Prompts come from [WildChat](https://huggingface.co/datasets/allenai/WildChat) (ODC-BY); cite its authors if you reuse derived data. Models: [Qwen2.5](https://huggingface.co/Qwen) (Apache 2.0).
