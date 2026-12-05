import argparse
import json
from pathlib import Path

from specdec import DRAFT, TARGET


def parse_drafts(items):
    return dict(item.split("=", 1) for item in items)


def main():
    p = argparse.ArgumentParser(prog="specdec")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompts")
    a.add_argument("--out", type=Path, default=Path("data"))
    a.add_argument("--train", type=int, default=2000)
    a.add_argument("--dev", type=int, default=150)
    a.add_argument("--eval", type=int, default=300)
    a.add_argument("--max-conversations", type=int, default=150_000)
    a.add_argument("--seed", type=int, default=0)
    t = sub.add_parser("teacher")
    t.add_argument("--prompts", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--max-new-tokens", type=int, default=128)
    t.add_argument("--device", default="mps")
    tr = sub.add_parser("train")
    tr.add_argument("--data", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch-size", type=int, default=8)
    tr.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimiser step (micro-batch = batch-size / grad-accum)")
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--rank", type=int, default=16)
    tr.add_argument("--device", default="mps")
    tr.add_argument("--kd", type=Path, default=None, help="soft targets from `specdec teacher-topk` (KL distillation)")
    tk = sub.add_parser("teacher-topk")
    tk.add_argument("--completions", type=Path, required=True)
    tk.add_argument("--out", type=Path, required=True)
    tk.add_argument("--k", type=int, default=32)
    tk.add_argument("--device", default="mps")
    e = sub.add_parser("evaluate")
    e.add_argument("--completions", type=Path, required=True)
    e.add_argument("--drafts", nargs="+", required=True, help="name=original|adapter dir|merged dir; first is the baseline")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6])
    e.add_argument("--device", default="mps")
    b = sub.add_parser("bench")
    b.add_argument("--completions", type=Path, required=True)
    b.add_argument("--drafts", nargs="+", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--k", type=int, default=4)
    b.add_argument("--limit", type=int, default=40)
    b.add_argument("--device", default="mps")
    args = p.parse_args()
    if args.cmd == "prompts":
        from specdec.prompts import write_prompts
        res = write_prompts(args.out, {"train": args.train, "dev": args.dev, "eval": args.eval},
                            args.max_conversations, args.seed)
    elif args.cmd == "teacher":
        from specdec.teacher import generate
        generate(args.prompts, args.out, TARGET, args.device, "float32", args.batch_size, args.max_new_tokens)
        res = {"out": str(args.out)}
    elif args.cmd == "teacher-topk":
        from specdec.kd import topk_logprobs
        res = topk_logprobs(args.completions, args.out, TARGET, args.k, args.device)
    elif args.cmd == "train":
        from specdec.train import train
        res = train(args.data, args.out, DRAFT, args.device, args.epochs, args.batch_size, args.lr, args.rank, grad_accum=args.grad_accum, kd=args.kd)
    elif args.cmd == "evaluate":
        from specdec.evaluate import evaluate
        res = evaluate(args.completions, parse_drafts(args.drafts), args.out, DRAFT, TARGET, args.device, tuple(args.ks))
        res = {n: {k: round(v["tokens_per_round"], 3) for k, v in d["by_k"].items()} for n, d in res["drafts"].items()}
    else:
        from specdec.bench import bench
        res = bench(args.completions, parse_drafts(args.drafts), args.out, DRAFT, TARGET, args.device, args.k, args.limit)
        res = {n: round(d["speedup_vs_greedy"], 3) for n, d in res["drafts"].items()}
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
