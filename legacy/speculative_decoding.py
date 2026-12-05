"""Compare greedy and speculative decoding with and without a KV cache."""

import argparse
from statistics import median
from time import perf_counter


DRAFT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TARGET_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def first_difference(expected, actual):
    for index, (left, right) in enumerate(zip(expected, actual)):
        if left != right:
            return index

    if len(expected) != len(actual):
        return min(len(expected), len(actual))

    return None


def check_match(label, expected, actual):
    index = first_difference(expected, actual)
    if index is None:
        print(f"{label}: all {len(actual)} token IDs match.")
        return True

    left = expected[index] if index < len(expected) else "<end>"
    right = actual[index] if index < len(actual) else "<end>"
    print(f"{label}: token {index + 1} differs ({left} vs {right}).")
    return False


def show_scores(label, scores, watch, cache_length, input_length):
    index, left, right = watch
    left_score = scores[left].item()
    right_score = scores[right].item()

    print(
        f"{label}, token {index + 1}: "
        f"id {left} = {left_score:.8f}, "
        f"id {right} = {right_score:.8f}, "
        f"delta = {left_score - right_score:+.8f} "
        f"| logits dtype: {scores.dtype} "
        f"| cached input: {cache_length}, new input: {input_length}"
    )


def cache_length(cache):
    return cache.get_seq_length() if cache is not None else 0


def crop_to(cache, length):
    extra = cache.get_seq_length() - length
    if extra > 0:
        cache.crop(-extra)


def forward(model, new_tokens, cache, device, use_cache):
    import torch

    return model(
        input_ids=torch.tensor([new_tokens], device=device),
        past_key_values=cache,
        use_cache=use_cache,
    )


def greedy_decode(
    prompt, model, device, max_new_tokens, eos_ids, use_cache, watch=None,
):
    import torch

    tokens = prompt.copy()
    cache = None

    with torch.inference_mode():
        for index in range(max_new_tokens):
            cached = cache_length(cache)
            new_tokens = tokens[cached:]
            output = forward(model, new_tokens, cache, device, use_cache)
            cache = output.past_key_values if use_cache else None

            scores = output.logits[0, -1]
            next_token = scores.argmax().item()

            if watch is not None and index == watch[0]:
                label = "Greedy cached" if use_cache else "Greedy uncached"
                show_scores(label, scores, watch, cached, len(new_tokens))

            tokens.append(next_token)
            if next_token in eos_ids:
                break

    return tokens[len(prompt):]


def speculative_decode(
    prompt, draft_model, target_model, device, max_new_tokens,
    draft_tokens, eos_ids, use_cache, report=False, trace=False, watch=None,
):
    import torch

    tokens = prompt.copy()
    limit = len(prompt) + max_new_tokens
    draft_cache = None
    target_cache = None
    proposed_total = 0
    accepted_total = 0
    rounds = 0

    with torch.inference_mode():
        while len(tokens) < limit:
            prefix_length = len(tokens)
            proposals = []

            for _ in range(min(draft_tokens, limit - prefix_length)):
                draft_context = tokens + proposals
                draft_input = draft_context[cache_length(draft_cache):]
                draft_output = forward(
                    draft_model, draft_input, draft_cache, device, use_cache,
                )
                draft_cache = draft_output.past_key_values if use_cache else None
                proposal = draft_output.logits[0, -1].argmax().item()
                proposals.append(proposal)

                if proposal in eos_ids:
                    break

            target_cached = cache_length(target_cache)
            target_input = tokens[target_cached:] + proposals
            target_output = forward(
                target_model, target_input, target_cache, device, use_cache,
            )
            target_cache = target_output.past_key_values if use_cache else None

            # These rows predict each proposal and the token after the last one.
            scores = target_output.logits[0, -(len(proposals) + 1):]
            predictions = scores.argmax(dim=-1).tolist()

            accepted = 0
            for proposal, prediction in zip(proposals, predictions):
                if proposal != prediction:
                    break
                accepted += 1

            emitted = proposals[:accepted]
            if len(tokens) + accepted < limit and (
                not emitted or emitted[-1] not in eos_ids
            ):
                emitted.append(predictions[accepted])

            if report:
                proposed_total += len(proposals)
                accepted_total += accepted
                rounds += 1

            if trace:
                print(
                    f"Draft {proposals} | accepted {accepted}/{len(proposals)}"
                    f" | emitted {emitted}"
                )

            if watch is not None:
                offset = len(prompt) + watch[0] - prefix_length
                if 0 <= offset < len(emitted):
                    show_scores(
                        "Speculative cached" if use_cache else "Speculative uncached",
                        scores[offset], watch, target_cached, len(target_input),
                    )

            tokens.extend(emitted)
            if len(tokens) == limit or emitted[-1] in eos_ids:
                break

            if use_cache:
                # The correction or extra token enters the cache next round.
                confirmed_length = prefix_length + accepted
                crop_to(target_cache, confirmed_length)
                crop_to(draft_cache, confirmed_length)

    if report:
        rate = accepted_total / proposed_total
        print(
            f"Draft accepted: {accepted_total}/{proposed_total} ({rate:.1%})"
            f" | rejected: {proposed_total - accepted_total}"
            f" | target rounds: {rounds}"
        )

    return tokens[len(prompt):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="Explain recursion in two sentences.")
    parser.add_argument("--draft-tokens", type=positive_int, default=4)
    parser.add_argument("--max-new-tokens", type=positive_int, default=24)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Try --device cpu.")

    print(f"Loading {DRAFT_MODEL} and {TARGET_MODEL} on {device}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL)
    draft_tokenizer = AutoTokenizer.from_pretrained(DRAFT_MODEL)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise SystemExit("The models must use the same token-to-ID mapping.")

    def load_model(model_id):
        model = AutoModelForCausalLM.from_pretrained(model_id)
        if args.fp32:
            model = model.float()
        return model.to(device).eval()

    draft_model = load_model(DRAFT_MODEL)
    target_model = load_model(TARGET_MODEL)

    if draft_model.config.vocab_size != target_model.config.vocab_size:
        raise SystemExit("The models must have the same output vocabulary size.")

    print(
        f"Weights dtype: draft={next(draft_model.parameters()).dtype}, "
        f"target={next(target_model.parameters()).dtype}"
    )

    eos = target_model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def run_greedy(use_cache, watch=None):
        return greedy_decode(
            prompt_ids, target_model, device, args.max_new_tokens,
            eos_ids, use_cache, watch=watch,
        )

    def run_speculative(use_cache, report=False, trace=False, watch=None):
        return speculative_decode(
            prompt_ids, draft_model, target_model, device,
            args.max_new_tokens, args.draft_tokens, eos_ids,
            use_cache, report=report, trace=trace, watch=watch,
        )

    def measure(decode):
        if device == "mps":
            torch.mps.synchronize()

        start = perf_counter()
        output = decode()

        if device == "mps":
            torch.mps.synchronize()

        return len(output) / (perf_counter() - start)

    greedy = run_greedy(use_cache=False)
    cached = run_greedy(use_cache=True)
    check_match("Greedy cached vs uncached", greedy, cached)

    speculative_cached = run_speculative(
        use_cache=True, report=True, trace=args.trace,
    )
    matches = check_match("Cached speculative check", cached, speculative_cached)

    if not matches:
        index = first_difference(cached, speculative_cached)

        if index < min(len(cached), len(speculative_cached)):
            left = cached[index]
            right = speculative_cached[index]
            watch = (index, left, right)

            print(f"Shared generated prefix: {index} tokens")
            for token_id in (left, right):
                text = tokenizer.decode([token_id])
                print(f"Token {token_id}: {text!r}")

            run_greedy(use_cache=True, watch=watch)
            run_speculative(use_cache=True, watch=watch)

            # Scores are comparable only when both runs saw the same prefix.
            if index < len(greedy) and greedy[:index] == cached[:index]:
                run_greedy(use_cache=False, watch=watch)

        raise SystemExit("Benchmark skipped: cached outputs differ.")

    speculative_uncached = run_speculative(use_cache=False)
    check_match("Uncached speculative check", greedy, speculative_uncached)

    if args.check_only:
        return

    greedy_speeds = []
    cached_speeds = []
    speculative_speeds = []

    for _ in range(args.repeats):
        greedy_speeds.append(measure(lambda: run_greedy(use_cache=False)))
        cached_speeds.append(measure(lambda: run_greedy(use_cache=True)))
        speculative_speeds.append(measure(lambda: run_speculative(use_cache=True)))

    greedy_speed = median(greedy_speeds)
    cached_speed = median(cached_speeds)
    speculative_speed = median(speculative_speeds)

    print(f"Greedy bez cachea:     {greedy_speed:.1f} tok/s")
    print(f"Greedy s cacheom:      {cached_speed:.1f} tok/s")
    print(f"KV cache ubrzanje:     {cached_speed / greedy_speed:.2f}x")
    print(f"Speculative s cacheom: {speculative_speed:.1f} tok/s")
    print(f"Speculative / greedy:  {speculative_speed / cached_speed:.2f}x")
    print(tokenizer.decode(cached, skip_special_tokens=True))


if __name__ == "__main__":
    main()
