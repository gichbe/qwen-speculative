"""Sample extra *train* prompts without touching dev/eval.

Uses the same eligibility filter and hash split as `specdec prompts`; keeps only prompts whose
hash bucket is train and that are not already in prompts_train.jsonl. dev/eval files are only
read, to assert there is no overlap.
"""
import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

from specdec.prompts import first_prompt, normalise, split_of

n_extra = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
data = Path("data")
out = data / "prompts_train_extra.jsonl"
if out.exists():
    raise FileExistsError(out)
load = lambda p: {normalise(json.loads(l)["prompt"]) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
existing = load(data / "prompts_train.jsonl")
held_out = load(data / "prompts_dev.jsonl") | load(data / "prompts_eval.jsonl")

rng = random.Random(1)
pool, seen, eligible = [], set(), 0
stream = load_dataset("allenai/WildChat", split="train", streaming=True)
for i, conv in enumerate(stream):
    if i >= 150_000:
        break
    text = first_prompt(conv)
    if text is None:
        continue
    key = normalise(text)
    if key in seen or key in existing or split_of(text) != "train":
        continue
    seen.add(key)
    assert key not in held_out
    eligible += 1
    if len(pool) < n_extra:
        pool.append(text)
    else:
        j = rng.randrange(eligible)
        if j < n_extra:
            pool[j] = text
with out.open("w", encoding="utf-8") as f:
    for i, t in enumerate(pool):
        f.write(json.dumps({"id": f"train2-{i:05d}", "prompt": t}, ensure_ascii=False) + "\n")
print(json.dumps({"extra": len(pool), "eligible_new": eligible, "seed": 1}))
