"""Wall-clock check on real decoding: greedy vs speculative, outputs must be identical."""
import json
import time
from pathlib import Path


def bench(completions, drafts, out_path: Path, base, target_name, device="mps", k=4, limit=40, max_new=128):
    import torch
    from specdec.decode import greedy, speculative
    from specdec.evaluate import load_draft
    from specdec.teacher import load_model
    rows = [json.loads(l) for l in Path(completions).read_text(encoding="utf-8").splitlines() if l.strip()][:limit]
    target = load_model(target_name, device, "float32")
    eos = target.generation_config.eos_token_id
    eos_ids = set([eos] if isinstance(eos, int) else eos)

    def timed(fn):
        if device == "mps":
            torch.mps.synchronize()
        t = time.perf_counter()
        out = fn()
        if device == "mps":
            torch.mps.synchronize()
        return out, time.perf_counter() - t

    greedy_out, greedy_t = [], []
    for r in rows:
        greedy(r["prompt_ids"], target, device, 4, eos_ids)  # warm-up
        o, t = timed(lambda: greedy(r["prompt_ids"], target, device, max_new, eos_ids))
        greedy_out.append(o)
        greedy_t.append(t)
    report = {"prompts": len(rows), "k": k, "max_new_tokens": max_new, "device": device,
              "greedy_tokens": sum(map(len, greedy_out)), "greedy_seconds": sum(greedy_t), "drafts": {}}
    for name, spec in drafts.items():
        draft = load_draft(spec, base, device)
        secs, same, acc, rounds = 0.0, 0, 0, 0
        for r, ref in zip(rows, greedy_out):
            (o, st), t = timed(lambda: speculative(r["prompt_ids"], draft, target, device, max_new, k, eos_ids))
            secs += t
            same += o == ref
            acc += st["accepted"]
            rounds += st["rounds"]
        report["drafts"][name] = {"seconds": secs, "identical_outputs": same,
                                  "speedup_vs_greedy": report["greedy_seconds"] / secs,
                                  "tokens_per_round": report["greedy_tokens"] / rounds}
        print(name, report["drafts"][name], flush=True)
        del draft
        if device == "mps":
            torch.mps.empty_cache()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
