"""Greedy target (teacher) completions in left-padded batches."""
import json
from pathlib import Path


def load_model(name, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype)).to(device).eval()


def chat_ids(tokenizer, prompt):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def generate(prompts_path: Path, out_path: Path, model_name, device="mps", dtype="float32",
             batch_size=8, max_new_tokens=128, max_prompt_tokens=512):
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = load_model(model_name, device, dtype)
    eos = model.generation_config.eos_token_id
    eos_ids = set([eos] if isinstance(eos, int) else eos)
    rows = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r | {"prompt_ids": chat_ids(tok, r["prompt"])} for r in rows if r["id"] not in done]
    todo = [r for r in todo if len(r["prompt_ids"]) <= max_prompt_tokens]
    todo.sort(key=lambda r: len(r["prompt_ids"]))  # less padding
    pad = tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos_ids))
    with out_path.open("a", encoding="utf-8") as f, torch.inference_mode():
        for b in range(0, len(todo), batch_size):
            batch = todo[b:b + batch_size]
            width = max(len(r["prompt_ids"]) for r in batch)
            ids = torch.tensor([[pad] * (width - len(r["prompt_ids"])) + r["prompt_ids"] for r in batch], device=device)
            mask = torch.tensor([[0] * (width - len(r["prompt_ids"])) + [1] * len(r["prompt_ids"]) for r in batch], device=device)
            out = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=pad, temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=1.0)  # Qwen's generation_config sets 1.1, which breaks pure greedy
            for r, seq in zip(batch, out[:, width:].tolist()):
                comp = []
                for t in seq:
                    comp.append(t)
                    if t in eos_ids:
                        break
                f.write(json.dumps({"id": r["id"], "prompt_ids": r["prompt_ids"], "completion_ids": comp}) + "\n")
            f.flush()
            if device == "mps":
                torch.mps.empty_cache()
            print(f"{min(b + batch_size, len(todo))}/{len(todo)}", flush=True)
