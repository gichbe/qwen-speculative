"""Greedy and speculative decoding with KV caches (adapted from legacy/speculative_decoding.py)."""
import torch
from transformers import DynamicCache


def _cache_len(cache):
    return cache.get_seq_length() if cache is not None else 0


def _crop(cache, length):
    extra = cache.get_seq_length() - length
    if extra > 0:
        cache.crop(-extra)


def _forward(model, ids, cache, device):
    return model(input_ids=torch.tensor([ids], device=device), past_key_values=cache, use_cache=True)


@torch.inference_mode()
def greedy(prompt, model, device, max_new_tokens, eos_ids):
    tokens, cache = list(prompt), DynamicCache()
    for _ in range(max_new_tokens):
        out = _forward(model, tokens[_cache_len(cache):], cache, device)
        cache = out.past_key_values
        nxt = out.logits[0, -1].argmax().item()
        tokens.append(nxt)
        if nxt in eos_ids:
            break
    return tokens[len(prompt):]


@torch.inference_mode()
def speculative(prompt, draft, target, device, max_new_tokens, k, eos_ids):
    """Lossless greedy speculative decoding. Returns (tokens, stats)."""
    tokens = list(prompt)
    limit = len(prompt) + max_new_tokens
    dcache, tcache = DynamicCache(), DynamicCache()
    stats = {"rounds": 0, "proposed": 0, "accepted": 0}
    while len(tokens) < limit:
        start, proposals = len(tokens), []
        for _ in range(min(k, limit - start)):
            ctx = tokens + proposals
            out = _forward(draft, ctx[_cache_len(dcache):], dcache, device)
            dcache = out.past_key_values
            proposals.append(out.logits[0, -1].argmax().item())
            if proposals[-1] in eos_ids:
                break
        tcached = _cache_len(tcache)
        out = _forward(target, tokens[tcached:] + proposals, tcache, device)
        tcache = out.past_key_values
        preds = out.logits[0, -(len(proposals) + 1):].argmax(-1).tolist()
        accepted = 0
        for p, q in zip(proposals, preds):
            if p != q:
                break
            accepted += 1
        emitted = proposals[:accepted]
        if start + accepted < limit and (not emitted or emitted[-1] not in eos_ids):
            emitted.append(preds[accepted])
        stats["rounds"] += 1
        stats["proposed"] += len(proposals)
        stats["accepted"] += accepted
        tokens.extend(emitted)
        if len(tokens) >= limit or emitted[-1] in eos_ids:
            break
        _crop(tcache, start + accepted)
        _crop(dcache, start + accepted)
    return tokens[len(prompt):], stats
