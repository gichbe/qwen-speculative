"""LoRA distillation of the draft on the target's greedy completions (sequence-level KD).

With greedy verification a proposal is accepted iff it equals the target's argmax, so the
right objective is to predict the target's own greedy tokens given the target's prefixes:
cross-entropy on target completions. One adapter is saved per epoch; the epoch is chosen
on the dev split, never on eval.
"""
import json
import random
import time
from pathlib import Path


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def batches(rows, batch_size, rng, pad_id):
    import torch
    order = list(range(len(rows)))
    rng.shuffle(order)
    # Bucket by length for less padding, then shuffle the buckets.
    order.sort(key=lambda i: len(rows[i]["prompt_ids"]) + len(rows[i]["completion_ids"]))
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(chunks)
    for chunk in chunks:
        seqs = [rows[i]["prompt_ids"] + rows[i]["completion_ids"] for i in chunk]
        labs = [[-100] * len(rows[i]["prompt_ids"]) + rows[i]["completion_ids"] for i in chunk]
        w = max(map(len, seqs))
        ids = torch.tensor([s + [pad_id] * (w - len(s)) for s in seqs])
        mask = torch.tensor([[1] * len(s) + [0] * (w - len(s)) for s in seqs])
        labels = torch.tensor([l + [-100] * (w - len(l)) for l in labs])
        yield ids, mask, labels, chunk


def completion_loss(model, ids, mask, labels):
    """Mean cross-entropy over completion tokens. Projects only the labelled positions onto the
    151k vocabulary, so memory scales with completion length, not prompt + completion."""
    import torch
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    target = labels[:, 1:]
    keep = target != -100
    logits = model.lm_head(hidden[keep]).float()
    return torch.nn.functional.cross_entropy(logits, target[keep])


def train(data, out_dir: Path, base, device="mps", epochs=3, batch_size=8, lr=2e-4, rank=16,
          warmup=0.05, seed=42, grad_accum=1, max_skipped=10, kd=None):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if out_dir.exists():
        raise FileExistsError(out_dir)
    rows = load_rows(data)
    soft = None
    if kd is not None:
        from specdec.kd import SoftTargets, soft_loss
        soft = SoftTargets(kd, rows)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg).to(device)
    model.print_trainable_parameters()
    inner = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * ((len(rows) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(warmup * steps))) * max(0.0, (steps - s) / steps))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out_dir.mkdir(parents=True)
    history, step, t0, skipped = [], 0, time.time(), []
    for epoch in range(1, epochs + 1):
        model.train()
        total = n = 0
        for ids, mask, labels, chunk in batches(rows, batch_size, rng, pad):
            # Split the batch into micro-batches; weight each by its share of completion tokens so
            # the gradient equals that of the full batch.
            opt.zero_grad(set_to_none=True)
            n_tok = int((labels[:, 1:] != -100).sum())
            loss = 0.0
            finite = True
            for part in range(grad_accum):
                sl = slice(part, None, grad_accum)
                if ids[sl].shape[0] == 0:
                    continue
                w = int((labels[sl][:, 1:] != -100).sum()) / n_tok
                if soft is None:
                    part_loss = completion_loss(inner, ids[sl].to(device), mask[sl].to(device), labels[sl].to(device)) * w
                else:
                    t_ids, t_probs = soft.for_rows(chunk[sl])
                    part_loss = soft_loss(inner, ids[sl].to(device), mask[sl].to(device), labels[sl].to(device),
                                          t_ids.to(device), t_probs.to(device)) * w
                if not torch.isfinite(part_loss):
                    finite = False  # transient MPS NaNs: skip this optimiser step, see max_skipped
                    break
                part_loss.backward()
                loss += part_loss.detach()
            if device == "mps":
                torch.mps.empty_cache()
            if finite:
                finite = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(params, 1.0)))
            if not finite:
                opt.zero_grad(set_to_none=True)
                skipped.append(step)
                print(f"non-finite loss/grad at step {step}, skipped ({len(skipped)})", flush=True)
                if len(skipped) > max_skipped:
                    raise RuntimeError(f"more than {max_skipped} non-finite steps: {skipped}")
                sched.step()
                step += 1
                continue
            opt.step()
            sched.step()
            step += 1
            total += loss.item()
            n += 1
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {total / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if device == "mps" and step % 50 == 0:
                torch.mps.empty_cache()
        model.save_pretrained(out_dir / f"epoch{epoch}")
        history.append({"epoch": epoch, "train_loss": total / n})
    report = {"base": base, "data": str(data), "rows": len(rows), "epochs": epochs, "batch_size": batch_size,
              "lr": lr, "rank": rank, "grad_accum": grad_accum, "seed": seed, "history": history, "skipped_steps": skipped, "kd": str(kd) if kd else None,
              "versions": {"torch": torch.__version__}}
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
