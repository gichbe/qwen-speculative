"""Exact acceptance statistics for greedy speculative decoding from two forward passes.

With greedy verification the output equals the target's greedy sequence s. Before the first
rejected proposal, the draft sees exactly the prefix of s, so the number of accepted proposals
in a round starting at position p is the run of positions i >= p where the draft's argmax given
s[:i] equals s[i], capped at k. One forward pass of each model over prompt + s gives all of them.
"""


def simulate(matches, k, max_new):
    """matches[i]: the draft's argmax at completion position i equals the target token.

    Returns rounds, proposed, accepted, emitted for lookahead k. The completion has
    len(matches) tokens and was capped at max_new new tokens. Proposal counts assume the
    draft proposes min(k, max_new - p) tokens unless it proposes the closing EOS; when the
    draft wrongly proposes EOS mid-round it stops early, so `proposed` is an upper bound.
    rounds, accepted and emitted are exact.
    """
    n = len(matches)
    p = rounds = proposed = accepted = 0
    while p < n:
        a = 0
        while a < min(k, n - p) and matches[p + a]:
            a += 1
        done = p + a == n
        proposed += a if done and n < max_new else min(k, max_new - p)
        accepted += a
        rounds += 1
        p += a if done else a + 1
    return {"rounds": rounds, "proposed": proposed, "accepted": accepted, "emitted": n}


def match_vector(prompt_ids, completion_ids, draft, target, device):
    """Returns (matches, consistent): draft argmax == target argmax at each completion position,
    truncated at the first position where the stored completion disagrees with the target."""
    import torch
    ids = torch.tensor([list(prompt_ids) + list(completion_ids)], device=device)
    with torch.inference_mode():
        t = target(input_ids=ids).logits[0].argmax(-1).tolist()
        d = draft(input_ids=ids).logits[0].argmax(-1).tolist()
    start = len(prompt_ids) - 1  # logits at position j predict token j + 1
    matches, consistent = [], True
    for i, tok in enumerate(completion_ids):
        if t[start + i] != tok:
            consistent = False
            break
        matches.append(d[start + i] == tok)
    return matches, consistent
