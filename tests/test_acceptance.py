"""The two-pass acceptance simulation must equal real speculative decoding."""
import random

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from specdec.acceptance import match_vector, simulate
from specdec.decode import greedy, speculative


def tiny(seed, layers):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    return Qwen2ForCausalLM(cfg).eval()


def test_simulation_matches_real_decoding():
    target, draft = tiny(0, 2), tiny(0, 1)  # same embeddings -> partial agreement
    with torch.no_grad():
        for name, param in draft.named_parameters():
            if "layers.0" in name:
                param.copy_(dict(target.named_parameters())[name])
    rng = random.Random(0)
    eos = {0}
    checked = 0
    for trial in range(12):
        prompt = [rng.randrange(1, 50) for _ in range(rng.randrange(3, 10))]
        max_new = rng.choice([8, 20, 40])
        ref = greedy(prompt, target, "cpu", max_new, eos)
        for k in (1, 3, 5):
            out, stats = speculative(prompt, draft, target, "cpu", max_new, k, eos)
            assert out == ref  # lossless
            matches, consistent = match_vector(prompt, ref, draft, target, "cpu")
            assert consistent
            sim = simulate(matches, k, max_new)
            assert (sim["rounds"], sim["accepted"], sim["emitted"]) == (stats["rounds"], stats["accepted"], len(out))
            # proposed is an upper bound: a draft that wrongly proposes EOS stops early.
            assert sim["proposed"] >= stats["proposed"]
            checked += 1
    assert checked == 36


def test_simulate_edge_cases():
    assert simulate([True] * 8, 4, 8) == {"rounds": 2, "proposed": 7, "accepted": 7, "emitted": 8}
    assert simulate([False] * 3, 4, 10)["rounds"] == 3
    assert simulate([True, False, True], 2, 10) == {"rounds": 2, "proposed": 3, "accepted": 2, "emitted": 3}


def test_completion_loss_matches_hf_loss():
    import torch
    from specdec.train import completion_loss
    torch.manual_seed(0)
    model = tiny(0, 2)
    ids = torch.randint(0, 50, (2, 12))
    mask = torch.ones_like(ids); mask[1, 9:] = 0
    labels = ids.clone(); labels[:, :5] = -100; labels[1, 9:] = -100
    ref = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert torch.allclose(completion_loss(model, ids, mask, labels), ref, atol=1e-5)


def test_teacher_output_is_pure_greedy(tmp_path, monkeypatch):
    """Stored completions must equal the target's argmax under a full forward pass,
    including when the model's generation_config sets a repetition penalty."""
    import json
    import torch
    from specdec import teacher
    model = tiny(0, 2)
    model.generation_config.repetition_penalty = 50.0
    model.generation_config.eos_token_id = 0

    class Tok:
        pad_token_id = 0
        @classmethod
        def from_pretrained(cls, name):
            return cls()

    monkeypatch.setattr(teacher, "load_model", lambda *a, **k: model)
    monkeypatch.setattr(teacher, "chat_ids", lambda tok, text: [int(c) % 40 + 1 for c in text.split()])
    monkeypatch.setattr("transformers.AutoTokenizer", Tok)
    prompts = tmp_path / "p.jsonl"
    prompts.write_text("".join(json.dumps({"id": i, "prompt": " ".join(str(i * 7 + j) for j in range(3 + i))}) + "\n" for i in range(5)))
    out = tmp_path / "c.jsonl"
    teacher.generate(prompts, out, "tiny", device="cpu", batch_size=3, max_new_tokens=20)
    for row in map(json.loads, out.read_text().splitlines()):
        ids = torch.tensor([row["prompt_ids"] + row["completion_ids"]])
        with torch.inference_mode():
            pred = model(input_ids=ids).logits[0].argmax(-1).tolist()
        s = len(row["prompt_ids"]) - 1
        assert pred[s:s + len(row["completion_ids"])] == row["completion_ids"]


def test_soft_loss_with_full_vocab_equals_kl_cross_entropy():
    """With k = vocab the soft loss is the exact cross-entropy to the teacher distribution;
    with a one-hot teacher it reduces to completion_loss."""
    import torch
    from specdec.kd import soft_loss
    from specdec.train import completion_loss
    torch.manual_seed(0)
    student, teacher = tiny(0, 1), tiny(1, 2)
    ids = torch.randint(0, 50, (2, 12))
    mask = torch.ones_like(ids)
    labels = ids.clone(); labels[:, :5] = -100
    keep = labels[:, 1:] != -100
    with torch.no_grad():
        p_t = torch.softmax(teacher(input_ids=ids).logits[:, :-1][keep], -1)
    t_ids = torch.arange(50).expand(p_t.shape[0], 50)
    logp_s = torch.log_softmax(student(input_ids=ids).logits[:, :-1][keep], -1)
    ref = -(p_t * logp_s).sum(-1).mean()
    assert torch.allclose(soft_loss(student, ids, mask, labels, t_ids, p_t), ref, atol=1e-5)
    one_hot = torch.nn.functional.one_hot(labels[:, 1:][keep], 50).float()
    assert torch.allclose(soft_loss(student, ids, mask, labels, t_ids, one_hot),
                          completion_loss(student, ids, mask, labels), atol=1e-5)
