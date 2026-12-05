"""Acceptance of draft models on held-out target completions, with prompt-level bootstrap CIs."""
import json
import time
from pathlib import Path

import numpy as np

from specdec.acceptance import match_vector, simulate


def load_draft(spec, base, device):
    """spec: 'original', a merged checkpoint dir, or a LoRA adapter dir."""
    import torch
    from transformers import AutoModelForCausalLM
    if spec == "original":
        return AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32).to(device).eval()
    path = Path(spec)
    if (path / "adapter_config.json").exists():
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
        return PeftModel.from_pretrained(model, path).merge_and_unload().to(device).eval()
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()


def matches_for(rows, draft, target, device):
    out = []
    for r in rows:
        m, ok = match_vector(r["prompt_ids"], r["completion_ids"], draft, target, device)
        out.append({"id": r["id"], "matches": m, "consistent": ok})
    return out


def summarise(per_prompt, k, max_new, n_boot=2000, seed=0):
    sims = [simulate(p["matches"], k, max_new) for p in per_prompt if p["matches"]]
    em = np.array([s["emitted"] for s in sims], float)
    rd = np.array([s["rounds"] for s in sims], float)
    ac = np.array([s["accepted"] for s in sims], float)
    pr = np.array([s["proposed"] for s in sims], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sims), (n_boot, len(sims)))
    tpr = em.sum() / rd.sum()
    boot = em[idx].sum(1) / rd[idx].sum(1)
    return {"k": k, "prompts": len(sims), "tokens_per_round": float(tpr),
            "tokens_per_round_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "acceptance_lower_bound": float(ac.sum() / pr.sum()),
            "position_match_rate": float(sum(sum(p["matches"]) for p in per_prompt) / sum(len(p["matches"]) for p in per_prompt)),
            "_em": em, "_rd": rd}


def paired_diff(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a["_em"]), (n_boot, len(a["_em"])))
    d = a["_em"][idx].sum(1) / a["_rd"][idx].sum(1) - b["_em"][idx].sum(1) / b["_rd"][idx].sum(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def forward_cost_ratio(draft, target, device, length=300, reps=20):
    """Time of one cached single-token draft step relative to one target step."""
    import torch
    from transformers import DynamicCache

    def step_time(model):
        ids = torch.randint(0, 1000, (1, length), device=device)
        with torch.inference_mode():
            cache = DynamicCache()
            model(input_ids=ids, past_key_values=cache, use_cache=True)
            nxt = ids[:, -1:]
            for _ in range(3):
                model(input_ids=nxt, past_key_values=cache, use_cache=True)
            if device == "mps":
                torch.mps.synchronize()
            t = time.perf_counter()
            for _ in range(reps):
                model(input_ids=nxt, past_key_values=cache, use_cache=True)
            if device == "mps":
                torch.mps.synchronize()
            return (time.perf_counter() - t) / reps
    return step_time(draft) / step_time(target)


def evaluate(completions, drafts, out_path: Path, base, target_name, device="mps", ks=(2, 4, 6), max_new=128):
    from specdec.teacher import load_model
    rows = [json.loads(l) for l in Path(completions).read_text(encoding="utf-8").splitlines() if l.strip()]
    target = load_model(target_name, device, "float32")
    results, per = {}, {}
    ratio = None
    for name, spec in drafts.items():
        draft = load_draft(spec, base, device)
        if ratio is None:
            ratio = forward_cost_ratio(draft, target, device)
        mv = matches_for(rows, draft, target, device)
        per[name] = {k: summarise(mv, k, max_new) for k in ks}
        results[name] = {"spec": spec, "inconsistent_prompts": sum(not m["consistent"] for m in mv), "by_k": {}}
        for k in ks:
            s = per[name][k]
            est = s["tokens_per_round"] / (1 + k * ratio)
            results[name]["by_k"][k] = {x: v for x, v in s.items() if not x.startswith("_")} | {"estimated_speedup": est}
        del draft
        if device == "mps":
            import torch
            torch.mps.empty_cache()
        print(name, {k: round(per[name][k]["tokens_per_round"], 3) for k in ks}, flush=True)
    base_name = next(iter(drafts))
    diffs = {f"{n} - {base_name}": {k: paired_diff(per[n][k], per[base_name][k]) for k in ks}
             for n in drafts if n != base_name}
    report = {"completions": str(completions), "rows": len(rows), "max_new_tokens": max_new,
              "draft_target_step_cost_ratio": ratio, "drafts": results, "tokens_per_round_differences_ci95": diffs,
              "note": "tokens_per_round and accepted counts are exact for greedy verification; "
                      "acceptance is a lower bound (proposed is an upper bound); estimated_speedup = "
                      "tokens_per_round / (1 + k * draft/target step-time ratio), ignoring verification overhead."}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
