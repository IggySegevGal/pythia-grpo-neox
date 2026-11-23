# Offline evaluation of one HF model on fixed prompts, sampled like the GRPO rollouts
# (P = 2049 - 160 prompt tokens, L = 160 new tokens, G samples per prompt, fp32, same seed per prompt for every model).
# Per prompt it stores: reward vs the own true continuation (MPNet, MiniLM), MPNet vs the next prompt's continuation
# ("wrong key"), specificity = own - wrong, similarity among the G samples (self_sim), the model's own NLL of its
# samples at temperature 1 (confidence), and distinct-2.
#
# Evaluate (1 GPU, inside pythia:flash from /gpt-neox):
#   PYTHONPATH=/gpt-neox python tools/eval_grpo.py --shuffle <train *_shuffle_idx.npy> --hf-dir hf-long4-lam0.2 \
#       --temperature 1.0 --out eval-lam0.2-t1.0
# -> eval-lam0.2-t1.0.pt (per-prompt values) and eval-lam0.2-t1.0.txt (means +- standard error over prompts).
# Paired comparison of two evaluations on the same prompts (no GPU):
#   python tools/eval_grpo.py --pair eval-lam0-t1.0.pt eval-lam0.2-t1.0.pt
import argparse

import numpy as np
import torch
import torch.nn.functional as F

METRICS = ["mpnet", "minilm", "mpnet_wrong", "specificity", "self_sim", "sample_nll", "distinct2"]


def fmt(x):
    x = np.asarray(x, dtype=np.float64)
    return f"{x.mean():+.4f} +- {x.std(ddof=1) / np.sqrt(len(x)):.4f}"


def pair(path_a, path_b):
    A, B = torch.load(path_a), torch.load(path_b)
    assert A["prompt_ids"] == B["prompt_ids"], "the two evaluations used different prompts"
    print(f"B minus A, paired over {len(A['prompt_ids'])} prompts\n   A = {path_a}\n   B = {path_b}")
    for m in METRICS:
        d = np.asarray(B[m]) - np.asarray(A[m])
        print(f"   {m:12s} A {np.mean(A[m]):.4f} | B {np.mean(B[m]):.4f} | B-A {fmt(d)} ({int((d > 0).sum())}/{len(d)} prompts B>A)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, metavar=("A.pt", "B.pt"), help="compare two saved evaluations, then exit")
    p.add_argument("--shuffle", help="path to the train *_shuffle_idx.npy")
    p.add_argument("--hf-dir")
    p.add_argument("--tok-dir", default="hf-eleuther-143000")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--start-step", type=int, default=144001, help="prompts = the first sequences of this step's batch")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--group", type=int, default=8, help="samples per prompt (G)")
    p.add_argument("--gen-len", type=int, default=160)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out")
    a = p.parse_args()
    if a.pair:
        pair(*a.pair)
        return
    assert a.shuffle and a.hf_dir and a.out, "--shuffle, --hf-dir and --out are required"

    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    from megatron.data.indexed_dataset import make_dataset
    from megatron.grpo import RewardEncoder, _distinct, _to_text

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

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(a.tok_dir)
    L, G, n = a.gen_len, a.group, a.n_prompts
    P = 2049 - L
    base = (a.start_step - 1) * a.batch
    rows = [sample(base + j) for j in range(n)]  # no filtering: the same kind of prompts as in training
    prompts = [torch.from_numpy(r[:P]) for r in rows]
    truths = [r[P:].tolist() for r in rows]

    model = GPTNeoXForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float32).to(dev).eval()
    model.config.eos_token_id = None  # never stop early, as in training
    suppress = list(range(len(tok), model.config.vocab_size))

    samples, nll = [], []
    for k in range(n):
        with torch.no_grad(), torch.random.fork_rng(devices=[dev]):
            torch.manual_seed(a.seed * 1000003 + k)
            torch.cuda.manual_seed(a.seed * 1000003 + k)
            out = model.generate(prompts[k][None].to(dev), do_sample=True, temperature=a.temperature, top_k=0, top_p=1.0,
                                 max_new_tokens=L, num_return_sequences=G, suppress_tokens=suppress, use_cache=True)
            # confidence: the model's own NLL of the sampled tokens at temperature 1 (as grpo_sample_nll in training)
            h = model.gpt_neox(out[:, :-1]).last_hidden_state[:, -L:]
            lp = F.log_softmax(model.embed_out(h).float(), dim=-1)
            nll.append(float(-lp.gather(-1, out[:, -L:].unsqueeze(-1)).mean()))
        samples.append(out[:, P:].cpu())
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{n} prompts", flush=True)
    del model
    torch.cuda.empty_cache()

    s_ids = [samples[k][g].tolist() for k in range(n) for g in range(G)]
    s_txt = [_to_text(tok, x, "newline") for x in s_ids]
    t_txt = [_to_text(tok, x, "newline") for x in truths]
    res = {"prompt_ids": [base + j for j in range(n)], "hf_dir": a.hf_dir, "temperature": a.temperature,
           "sample_nll": nll, "samples": torch.stack(samples)}
    for name in ("mpnet", "minilm"):
        enc = RewardEncoder(name, dev)
        e_s, _ = enc.embed(texts=s_txt)
        e_t, _ = enc.embed(texts=t_txt)
        e_s = e_s.view(n, G, -1)
        res[name] = (e_s * e_t.unsqueeze(1)).sum(-1).mean(1).cpu().tolist()
        if name == "mpnet":
            res["mpnet_wrong"] = (e_s * e_t.roll(-1, 0).unsqueeze(1)).sum(-1).mean(1).cpu().tolist()
            gram = e_s @ e_s.transpose(1, 2)  # cosine between samples (embeddings are normalized)
            res["self_sim"] = ((gram.sum((1, 2)) - G) / (G * (G - 1))).cpu().tolist()
        del enc
    res["specificity"] = (np.asarray(res["mpnet"]) - np.asarray(res["mpnet_wrong"])).tolist()
    res["distinct2"] = [float(np.mean([_distinct(s_ids[k * G + g], 2) for g in range(G)])) for k in range(n)]

    torch.save(res, a.out + ".pt")
    lines = [f"{a.hf_dir} | temperature {a.temperature} | {n} prompts x {G} samples from step {a.start_step}"]
    lines += [f"   {m:12s} {fmt(res[m])}" for m in METRICS]
    with open(a.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
