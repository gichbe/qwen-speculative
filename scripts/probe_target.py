"""Feasibility probe (exploratory, dev prompts only): would a bigger target make speculative decoding pay off?

Measures the draft/target cached step-time ratio and real wall-clock speedup vs plain greedy for a
given target and dtype, with outputs checked for identity. Usage:
    python scripts/probe_target.py Qwen/Qwen2.5-3B-Instruct float16 20
"""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from specdec import DRAFT
from specdec.decode import greedy, speculative
from specdec.evaluate import forward_cost_ratio

target_name, dtype, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
ks = [2, 3, 4]
device, max_new = "mps", 128
dt = getattr(torch, dtype)


def load(name, adapter=None):
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    return m.to(device).eval()


def timed(fn):
    torch.mps.synchronize(); t = time.perf_counter(); out = fn(); torch.mps.synchronize()
    return out, time.perf_counter() - t


rows = [json.loads(l) for l in Path("data/completions_dev.jsonl").read_text().splitlines()][:limit]
target = load(target_name)
eos = target.generation_config.eos_token_id
eos_ids = set([eos] if isinstance(eos, int) else eos)
ref, g_secs = [], 0.0
for r in rows:
    greedy(r["prompt_ids"], target, device, 4, eos_ids)
    o, t = timed(lambda: greedy(r["prompt_ids"], target, device, max_new, eos_ids))
    ref.append(o); g_secs += t
report = {"target": target_name, "dtype": dtype, "prompts": len(rows), "greedy_seconds": g_secs,
          "greedy_tokens": sum(map(len, ref)), "drafts": {}}
print("greedy", round(g_secs, 1), "s", report["greedy_tokens"], "tokens", flush=True)
for name, adapter in [("original", None), ("distilled", "runs/distilled_8k_kd_lr5e-5/epoch1")]:
    draft = load(DRAFT, adapter)
    res = {"step_cost_ratio": forward_cost_ratio(draft, target, device)}
    for k in ks:
        secs, same, rounds = 0.0, 0, 0
        for r, o_ref in zip(rows, ref):
            (o, st), t = timed(lambda: speculative(r["prompt_ids"], draft, target, device, max_new, k, eos_ids))
            secs += t; same += o == o_ref; rounds += st["rounds"]
        res[f"k{k}"] = {"speedup_vs_greedy": g_secs / secs, "identical": same,
                        "tokens_per_round": report["greedy_tokens"] / rounds}
    report["drafts"][name] = res
    print(name, json.dumps(res), flush=True)
    del draft; torch.mps.empty_cache()
out = Path(f"runs/probe_{target_name.split('/')[-1]}_{dtype}.json")
out.write_text(json.dumps(report, indent=2) + "\n")
