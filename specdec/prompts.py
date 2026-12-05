"""Sample first user turns from English WildChat conversations into train/dev/eval prompt sets.

Splits are assigned by a hash of the normalised prompt text, so a prompt repeated across
conversations can never land in two splits.
"""
import hashlib
import json
import random
import re
from pathlib import Path

NON_LATIN = re.compile(r"[Ͱ-ϿЀ-ӿ֐-ۿऀ-෿฀-๿぀-ヿ㐀-鿿가-힯]")


def normalise(text):
    return " ".join(text.lower().split())


def split_of(text):
    bucket = int(hashlib.sha256(normalise(text).encode()).hexdigest(), 16) % 20
    return "eval" if bucket == 0 else "dev" if bucket == 1 else "train"


def first_prompt(conv, min_chars=15, max_chars=1000):
    if conv.get("toxic") or conv.get("redacted"):
        return None
    turns = conv.get("conversation") or []
    if not turns or turns[0].get("role") != "user" or turns[0].get("language") != "English":
        return None
    text = (turns[0].get("content") or "").strip()
    if not min_chars <= len(text) <= max_chars or NON_LATIN.search(text):
        return None
    return text


def sample(conversations, sizes, max_conversations, seed=0):
    rng = random.Random(seed)
    pools = {name: [] for name in sizes}
    seen_count = {name: 0 for name in sizes}
    seen = set()
    for scanned, conv in enumerate(conversations):
        if scanned >= max_conversations:
            break
        text = first_prompt(conv)
        if text is None or normalise(text) in seen:
            continue
        seen.add(normalise(text))
        name = split_of(text)
        seen_count[name] += 1
        pool, cap = pools[name], sizes[name]
        if len(pool) < cap:
            pool.append(text)
        else:
            j = rng.randrange(seen_count[name])
            if j < cap:
                pool[j] = text
    return pools, {"conversations_scanned": min(scanned + 1, max_conversations), "eligible": seen_count, "seed": seed}


def write_prompts(out_dir: Path, sizes, max_conversations, seed=0, revision="main"):
    from datasets import load_dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    stream = load_dataset("allenai/WildChat", split="train", streaming=True, revision=revision)
    pools, manifest = sample(stream, sizes, max_conversations, seed)
    for name, texts in pools.items():
        path = out_dir / f"prompts_{name}.jsonl"
        if path.exists():
            raise FileExistsError(path)
        with path.open("w", encoding="utf-8") as f:
            for i, t in enumerate(texts):
                f.write(json.dumps({"id": f"{name}-{i:05d}", "prompt": t}, ensure_ascii=False) + "\n")
    manifest |= {"sizes": {k: len(v) for k, v in pools.items()}, "revision": revision}
    (out_dir / "prompts_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
