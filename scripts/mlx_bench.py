"""Exploratory wall-clock check of speculative decoding in MLX (dev prompts only).

For each target, plain greedy vs mlx-lm speculative decoding with each draft and lookahead k.
Speedup is relative to greedy with the same target; outputs are compared token by token.
Usage: python scripts/mlx_bench.py OUT.json LIMIT TARGET[,TARGET...] K[,K...]
Drafts: original Qwen2.5-0.5B-Instruct and the distilled draft merged at runs/merged_distilled_0.5b.
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step

out_path, limit = Path(sys.argv[1]), int(sys.argv[2])
targets, ks = sys.argv[3].split(","), [int(k) for k in sys.argv[4].split(",")]
drafts = {"original": "Qwen/Qwen2.5-0.5B-Instruct", "distilled": "runs/merged_distilled_0.5b"}
MAX_NEW = 128
rows = [json.loads(l) for l in Path("data/completions_dev.jsonl").read_text().splitlines()][:limit]


def run(gen, eos):
    toks, drafted = [], 0
    for item in gen:
        tok = int(item[0])
        toks.append(tok)
        drafted += bool(item[2]) if len(item) > 2 else 0
        if tok in eos or len(toks) >= MAX_NEW:
            break
    return toks, drafted


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


report = {"prompts": len(rows), "max_new_tokens": MAX_NEW, "mlx_device": str(mx.default_device()), "targets": {}}
for target_name in targets:
    target, tok = load(target_name)
    eos = set(tok.eos_token_ids)
    prompts = [mx.array(r["prompt_ids"]) for r in rows]
    run(generate_step(prompts[0], target, max_tokens=8), eos)  # warm-up
    ref, g_secs = [], 0.0
    for p in prompts:
        (o, _), t = timed(lambda: run(generate_step(p, target, max_tokens=MAX_NEW), eos))
        ref.append(o); g_secs += t
    n_tok = sum(map(len, ref))
    res = {"greedy_seconds": g_secs, "greedy_tokens": n_tok, "greedy_tok_per_s": n_tok / g_secs, "drafts": {}}
    print(target_name, "greedy", round(n_tok / g_secs, 1), "tok/s", flush=True)
    for d_name, d_path in drafts.items():
        if not Path(d_path).exists() and d_name != "original":
            continue
        draft, _ = load(d_path)
        run(speculative_generate_step(prompts[0], target, draft, num_draft_tokens=2, max_tokens=8), eos)
        for k in ks:
            secs, same, drafted = 0.0, 0, 0
            for p, o_ref in zip(prompts, ref):
                (o, acc), t = timed(lambda: run(speculative_generate_step(p, target, draft, num_draft_tokens=k,
                                                                         max_tokens=MAX_NEW), eos))
                secs += t; same += o == o_ref; drafted += acc
            r = {"speedup_vs_greedy": g_secs / secs, "identical": same, "draft_token_share": drafted / n_tok}
            res["drafts"].setdefault(d_name, {})[f"k{k}"] = r
            print(target_name, d_name, k, json.dumps({a: round(b, 3) for a, b in r.items()}), flush=True)
        del draft
        mx.clear_cache()
    report["targets"][target_name] = res
    del target
    mx.clear_cache()
    out_path.write_text(json.dumps(report, indent=2) + "\n")
