"""Generate teacher completions, train a Qwen draft, and compare it with the original."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys


DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-1.5B-Instruct"

TRAIN_PROMPTS = (
    "Write a Python function to merge two sorted lists.",
    "Write a Python function that checks whether parentheses are balanced.",
    "Implement breadth-first traversal of a graph in Python.",
    "Write a Python function to group words that are anagrams.",
    "Implement a queue with two stacks in Python.",
    "Show a Python function that counts the frequency of words in a string.",
    "Write a SQL query to find customers with no orders.",
    "Show a C++ example of passing a vector by const reference.",
    "Explain what a page fault is to a first-year computer science student.",
    "Explain the difference between latency and throughput.",
    "Explain why hash tables can have collisions.",
    "Explain how a database index speeds up a lookup.",
    "Explain the difference between a process and a thread.",
    "Explain why a large learning rate can cause oscillation.",
    "Explain what the stack stores during a function call.",
    "Explain how a Bloom filter can return a false positive.",
    "Write a short message asking a classmate to share their lecture notes.",
    "Draft a polite email asking to move a meeting to next week.",
    "Write a brief thank-you note after a technical interview.",
    "Write a short update to a team about a delayed software release.",
    "Write a message asking a landlord when a repair will be completed.",
    "Draft a two-sentence introduction for a data engineering study group.",
    "Write a short announcement about a schedule change for a workshop.",
    "Write a brief message asking a teammate to review a pull request.",
)

EVAL_PROMPTS = (
    "Write a Python function that implements binary search.",
    "Explain why sequential memory access is faster than random access.",
    "Write a short email asking a professor about a research assistant position.",
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def resolve_device(torch, requested):
    has_mps = torch.backends.mps.is_available()
    if requested == "mps" and not has_mps:
        raise SystemExit("MPS is unavailable. Use --device cpu.")
    if requested == "auto":
        return "mps" if has_mps else "cpu"
    return requested


def prepare(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.data.exists():
        raise SystemExit(f"Dataset already exists: {args.data}")
    if args.examples > len(TRAIN_PROMPTS):
        raise SystemExit(f"Maximum training examples: {len(TRAIN_PROMPTS)}")

    device = resolve_device(torch, args.device)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER)
    draft_tokenizer = AutoTokenizer.from_pretrained(DRAFT)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise SystemExit("Teacher and draft token vocabularies differ.")

    teacher = AutoModelForCausalLM.from_pretrained(TEACHER).float().to(device).eval()
    # A fixed seed makes smoke-test subsets and their ordering reproducible.
    prompts = random.Random(42).sample(TRAIN_PROMPTS, args.examples)
    rows = []

    with torch.inference_mode():
        for index, prompt in enumerate(prompts, 1):
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            input_ids = torch.tensor([prompt_ids], device=device)
            output = teacher.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                do_sample=False,
                use_cache=True,
                max_new_tokens=args.max_new_tokens,
            )
            completion_ids = output[0, len(prompt_ids):].tolist()
            rows.append({
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "completion_ids": completion_ids,
            })
            print(f"Prepared {index}/{len(prompts)} ({len(completion_ids)} tokens)", flush=True)

    with args.data.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Dataset: {args.data}")


def training_example(row):
    prompt_ids = row["prompt_ids"]
    completion_ids = row["completion_ids"]
    if not prompt_ids or not completion_ids:
        raise ValueError("Each training row needs prompt and completion tokens.")
    return prompt_ids + completion_ids, [-100] * len(prompt_ids) + completion_ids


def train(args):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}")

    with args.data.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise SystemExit(f"Dataset is empty: {args.data}")
    if any(row["prompt"] in EVAL_PROMPTS for row in rows):
        raise SystemExit("The dataset contains a benchmark prompt.")

    examples = [training_example(row) for row in rows]
    device = resolve_device(torch, args.device)
    torch.manual_seed(42)
    randomizer = random.Random(42)
    tokenizer = AutoTokenizer.from_pretrained(DRAFT)
    base = AutoModelForCausalLM.from_pretrained(DRAFT).float()
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "v_proj"],
            r=8,
            lora_alpha=16,
        ),
    ).to(device)
    model.train()
    model.print_trainable_parameters()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4)

    for epoch in range(1, args.epochs + 1):
        randomizer.shuffle(examples)
        losses = []
        for index, (token_ids, label_ids) in enumerate(examples, 1):
            optimizer.zero_grad(set_to_none=True)
            output = model(
                input_ids=torch.tensor([token_ids], device=device),
                labels=torch.tensor([label_ids], device=device),
                use_cache=False,
            )
            loss = output.loss
            loss_value = loss.detach().item()
            if not torch.isfinite(loss).item():
                raise SystemExit(f"Non-finite loss at epoch {epoch}, example {index}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            optimizer.step()
            losses.append(loss_value)
            print(f"Epoch {epoch} | example {index}/{len(examples)} | loss {loss_value:.3f}", flush=True)
        print(f"Epoch {epoch} mean loss: {sum(losses) / len(losses):.3f}")

    merged = model.eval().cpu().merge_and_unload()
    args.output.mkdir()
    merged.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Merged draft checkpoint: {args.output}")


def compare(args):
    directory = Path(__file__).resolve().parent
    if not (directory / "speculative_decoding.py").is_file():
        raise SystemExit("Put the current speculative_decoding.py next to this script.")
    if not (args.checkpoint / "config.json").is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    # Load each variant in a fresh process and reuse the existing benchmark.
    launcher = (
        "import sys; import speculative_decoding as benchmark; "
        "benchmark.DRAFT_MODEL = sys.argv.pop(1); benchmark.main()"
    )
    prompts = [EVAL_PROMPTS[args.case - 1]] if args.case else EVAL_PROMPTS
    failures = 0

    for prompt in prompts:
        for label, model in (("Original draft", DRAFT), ("Distilled draft", str(args.checkpoint.resolve()))):
            print(f"\n=== {label} | {prompt} ===", flush=True)
            command = [
                sys.executable, "-c", launcher, model,
                "--device", args.device, "--fp32", "--prompt", prompt,
                "--draft-tokens", str(args.draft_tokens),
                "--max-new-tokens", str(args.max_new_tokens),
            ]
            result = subprocess.run(command, cwd=directory, check=False)
            if result.returncode:
                failures += 1
                print(f"{label}: benchmark exited with code {result.returncode}.", flush=True)

    if failures:
        raise SystemExit(f"{failures} benchmark run(s) failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare_parser = commands.add_parser("prepare", help="Generate teacher completions.")
    prepare_parser.add_argument("--data", type=Path, default=Path("teacher_completions.jsonl"))
    prepare_parser.add_argument("--examples", type=positive_int, default=len(TRAIN_PROMPTS))
    prepare_parser.add_argument("--max-new-tokens", type=positive_int, default=64)
    prepare_parser.set_defaults(run=prepare)

    train_parser = commands.add_parser("train", help="Train LoRA and export a merged model.")
    train_parser.add_argument("--data", type=Path, default=Path("teacher_completions.jsonl"))
    train_parser.add_argument("--output", type=Path, default=Path("qwen_draft_distilled"))
    train_parser.add_argument("--epochs", type=positive_int, default=2)
    train_parser.set_defaults(run=train)

    compare_parser = commands.add_parser("compare", help="Benchmark original and distilled drafts.")
    compare_parser.add_argument("--checkpoint", type=Path, default=Path("qwen_draft_distilled"))
    compare_parser.add_argument("--case", type=int, choices=range(1, len(EVAL_PROMPTS) + 1))
    compare_parser.add_argument("--draft-tokens", type=positive_int, default=4)
    compare_parser.add_argument("--max-new-tokens", type=positive_int, default=96)
    compare_parser.set_defaults(run=compare)

    for command in (prepare_parser, train_parser, compare_parser):
        command.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
