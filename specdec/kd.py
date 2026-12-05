"""Soft targets for KL distillation: the target's top-k log-probabilities at every completion position.

Storing the full 151k-token distribution is infeasible, so only the top-k is kept and renormalised
(forward KL against the truncated teacher). `topk_logprobs` also checks that the teacher's argmax at
each position equals the stored greedy token, so soft and hard targets agree.
"""
import json
from pathlib import Path

import numpy as np


def topk_logprobs(completions: Path, out: Path, model_name, k=32, device="mps"):
    import torch
    from specdec.teacher import load_model
    if out.exists():
        raise FileExistsError(out)
    model = load_model(model_name, device, "float32")
    rows = [json.loads(l) for l in completions.read_text(encoding="utf-8").splitlines() if l.strip()]
    ids_out, lp_out, offsets, mismatched = [], [], [0], 0
    with torch.inference_mode():
        for i, r in enumerate(rows):
            seq = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device=device)
            s, n = len(r["prompt_ids"]) - 1, len(r["completion_ids"])
            logits = model(input_ids=seq).logits[0, s:s + n].float()
            lp = torch.log_softmax(logits, -1)
            top = lp.topk(k, -1)
            mismatched += int((top.indices[:, 0].cpu() != torch.tensor(r["completion_ids"])).any())
            ids_out.append(top.indices.cpu().numpy().astype(np.int32))
            lp_out.append(top.values.cpu().numpy().astype(np.float16))
            offsets.append(offsets[-1] + n)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
                if device == "mps":
                    torch.mps.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.concatenate(ids_out), logprobs=np.concatenate(lp_out), offsets=np.array(offsets),
             row_ids=np.array([r["id"] for r in rows]))
    mass = float(np.exp(np.concatenate(lp_out).astype(np.float32)).sum(-1).mean())
    return {"rows": len(rows), "k": k, "rows_with_argmax_mismatch": mismatched, "mean_topk_mass": mass}


class SoftTargets:
    def __init__(self, path, rows):
        z = np.load(path)
        assert list(z["row_ids"]) == [r["id"] for r in rows], "soft targets must align with the completions file"
        self.ids, self.logprobs, self.offsets = z["ids"], z["logprobs"], z["offsets"]

    def for_rows(self, row_indices):
        """(n_tokens, k) teacher indices and renormalised probabilities, in completion order of the rows."""
        import torch
        sl = [slice(self.offsets[i], self.offsets[i + 1]) for i in row_indices]
        ids = torch.from_numpy(np.concatenate([self.ids[s] for s in sl]).astype(np.int64))
        lp = torch.from_numpy(np.concatenate([self.logprobs[s] for s in sl]).astype(np.float32))
        return ids, torch.softmax(lp, -1)  # renormalise the truncated distribution


def soft_loss(model, ids, mask, labels, t_ids, t_probs):
    """Mean over completion tokens of -sum_j p_teacher(j) log p_student(j) over the teacher's top-k."""
    import torch
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    keep = labels[:, 1:] != -100
    logp = torch.log_softmax(model.lm_head(hidden[keep]).float(), -1)
    assert logp.shape[0] == t_ids.shape[0], (logp.shape, t_ids.shape)
    return -(t_probs * logp.gather(-1, t_ids)).sum(-1).mean()
