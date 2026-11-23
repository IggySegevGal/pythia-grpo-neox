# Blind side-by-side samples from two HF models on the same prompts, sampled like the GRPO rollouts
# (P = 2049 - 160 prompt tokens, L = 160 new tokens, temperature 1, no top-k/top-p, fp32, same seed per prompt).
# Run inside pythia:flash from /gpt-neox on 1 GPU:
#   PYTHONPATH=/gpt-neox python tools/sample_compare.py --shuffle <train *_shuffle_idx.npy> \
#       --hf-a hf-long4-lam0 --hf-b hf-long4-lam0.2 --step 144001 --out compare
# Prompts come from the training batch of --step (default 144001: after the 500-step runs, so neither model
# was updated on it). Only prompts whose true continuation stays in the same document and is mostly prose.
# Writes <out>-blind.txt (models hidden as X/Y, random per prompt) and <out>-key.txt (which is which + MPNet scores).
import argparse
import random

import numpy as np
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

from megatron.data.indexed_dataset import make_dataset
from megatron.grpo import EOD_ID, RewardEncoder, _to_text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shuffle", required=True, help="path to the train *_shuffle_idx.npy")
    p.add_argument("--hf-a", required=True)
    p.add_argument("--hf-b", required=True)
    p.add_argument("--tok-dir", default="hf-eleuther-143000")
    p.add_argument("--step", type=int, default=144001, help="training step whose batch supplies the prompts")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--n-prompts", type=int, default=10)
    p.add_argument("--samples", type=int, default=2, help="answers per prompt per model")
    p.add_argument("--gen-len", type=int, default=160)
    p.add_argument("--min-prose", type=float, default=0.85, help="min share of letters/spaces in the true continuation")
    p.add_argument("--show-chars", type=int, default=1200, help="prompt characters shown (the model sees all P tokens)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    # same reader as tools/frozen_ref.py (GPT2Dataset.__getitem__)
    stem = a.shuffle[: -len("_shuffle_idx.npy")]
    prefix = stem.split("_train_0_indexmap")[0]
    doc_idx = np.load(stem + "_doc_idx.npy", allow_pickle=True, mmap_mode="r")
    sample_idx = np.load(stem + "_sample_idx.npy", allow_pickle=True, mmap_mode="r")
    shuffle_idx = np.load(stem + "_shuffle_idx.npy", allow_pickle=True, mmap_mode="r")
    data = make_dataset(prefix, "mmap", True)

    def sample(i):
        i = shuffle_idx[i]
        doc_f, off_f = sample_idx[i]
        doc_l, off_l = sample_idx[i + 1]
        if doc_f == doc_l:
            s = data.get(doc_idx[doc_f], offset=off_f, length=off_l - off_f + 1)
        else:
            parts = [data.get(doc_idx[doc_f], offset=off_f)]
            for d in range(doc_f + 1, doc_l):
                parts.append(data.get(doc_idx[d]))
            parts.append(data.get(doc_idx[doc_l], length=off_l + 1))
            s = np.concatenate(parts)
        return np.array(s, dtype=np.int64)

    tok = AutoTokenizer.from_pretrained(a.tok_dir)
    L = a.gen_len
    P = 2049 - L

    # prompts: first sequences of the step's batch that pass the filters
    prompts, truths, picked = [], [], []
    base = (a.step - 1) * a.batch
    for j in range(a.batch):
        x = sample(base + j)
        t = x[P:]
        if EOD_ID in t or EOD_ID in x[P - 200:P]:
            continue  # continuation (or the text just before it) crosses a document boundary
        txt = tok.decode(t)
        if sum(c.isalpha() or c.isspace() for c in txt) / max(len(txt), 1) < a.min_prose:
            continue  # code, tables, numbers: hard to judge by eye
        prompts.append(torch.from_numpy(x[:P]))
        truths.append(t.tolist())
        picked.append(j)
        if len(prompts) == a.n_prompts:
            break
    n = len(prompts)
    print(f"{n} prompts from step {a.step}, batch positions {picked}", flush=True)

    # samples, one model at a time; the same seed per prompt for both models
    answers = {}
    for name, hf_dir in (("A", a.hf_a), ("B", a.hf_b)):
        model = GPTNeoXForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.float32).cuda().eval()
        model.config.eos_token_id = None  # never stop early, as in training
        suppress = list(range(len(tok), model.config.vocab_size))
        out = []
        for k in range(n):
            with torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(a.seed * 1000003 + k)
                torch.cuda.manual_seed(a.seed * 1000003 + k)
                g = model.generate(prompts[k][None].cuda(), do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                                   max_new_tokens=L, num_return_sequences=a.samples,
                                   suppress_tokens=suppress, use_cache=True)
            out.append([s[P:].tolist() for s in g])
        answers[name] = out
        print(f"model {name} ({hf_dir}) done", flush=True)
        del model
        torch.cuda.empty_cache()

    # MPNet reward vs the own true continuation, and vs the next prompt's continuation ("wrong key")
    enc = RewardEncoder("mpnet", torch.device("cuda"))
    t_txt = [_to_text(tok, t, "newline") for t in truths]
    e_t, _ = enc.embed(texts=t_txt)
    scores = {}
    for name in answers:
        s_txt = [_to_text(tok, s, "newline") for k in range(n) for s in answers[name][k]]
        e_s, _ = enc.embed(texts=s_txt)
        e_s = e_s.view(n, a.samples, -1)
        own = (e_s * e_t.unsqueeze(1)).sum(-1).cpu()
        wrong = (e_s * e_t.roll(-1, 0).unsqueeze(1)).sum(-1).cpu()
        scores[name] = (own, wrong)

    rng = random.Random(a.seed)
    with open(a.out + "-blind.txt", "w") as fb, open(a.out + "-key.txt", "w") as fk:
        fb.write("For each prompt: which answers (X or Y) continue the text better - closer in meaning to the\n"
                 "TRUE continuation, and more sensible on their own? Write X, Y or tie per prompt.\n\n")
        fk.write(f"A = {a.hf_a}\nB = {a.hf_b}\nstep {a.step}, batch positions {picked}\n\n")
        for k in range(n):
            x_is = "B" if rng.random() < 0.5 else "A"
            y_is = "A" if x_is == "B" else "B"
            ctx = _to_text(tok, prompts[k].tolist(), "newline")
            fb.write(f"==================== prompt {k + 1} ====================\n")
            fb.write(f"--- context (last {a.show_chars} characters) ---\n...{ctx[-a.show_chars:]}\n\n")
            fb.write(f"--- TRUE continuation ---\n{t_txt[k]}\n\n")
            fk.write(f"prompt {k + 1}: X = {x_is}, Y = {y_is}\n")
            for lab, name in (("X", x_is), ("Y", y_is)):
                for g in range(a.samples):
                    fb.write(f"--- {lab}{g + 1} ---\n{_to_text(tok, answers[name][k][g], 'newline')}\n\n")
                    own, wrong = scores[name]
                    fk.write(f"   {lab}{g + 1} ({name}): mpnet own {own[k, g]:.3f} | wrong key {wrong[k, g]:.3f}\n")
        fk.write("\nmeans per model (specificity = own - wrong key):\n")
        for name in ("A", "B"):
            own, wrong = scores[name]
            fk.write(f"   {name}: own {own.mean():.4f} | wrong key {wrong.mean():.4f} | specificity {(own - wrong).mean():.4f}\n")
    print(f"wrote {a.out}-blind.txt and {a.out}-key.txt", flush=True)


if __name__ == "__main__":
    main()
