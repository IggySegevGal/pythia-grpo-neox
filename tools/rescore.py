# Re-score the samples saved by tools/eval_grpo.py with other scorers. No generation and no training.
# Each sample is compared with its prompt's true continuation (own) and with the next prompt's (wrong), as in eval_grpo.py.
# Embedding scorers give <name> = cosine to own, <name>_wrong, <name>_spec = own - wrong.
# The NLI scorer reads (true continuation, sample) as (premise, hypothesis) and gives P(entail) - P(contradict):
# nli = own, nli_wrong, nli_spec, plus nli_con = P(contradict) on own.
# mpnet is the current reward: it must reproduce the value saved in the eval file, which checks the whole pipeline.
#
# Score (1 GPU, inside pythia:flash from /gpt-neox, PYTHONPATH=/gpt-neox):
#   python tools/rescore.py --shuffle <train *_shuffle_idx.npy> --evals eval1k-lam0-t1.0 eval1k-lam0.2-t1.0
# -> rescore-lam0-t1.0.pt / .txt (per-prompt values / means +- standard error over prompts).
# Paired comparison on the same prompts (no GPU):
#   python tools/rescore.py --pair rescore-lam0-t1.0.pt rescore-lam0.2-t1.0.pt
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from eval_facts import fmt

# name: (HF repo, max input tokens, pooling, text prefix). No prefix for BGE: it asks for one only on retrieval queries.
EMBEDDERS = {
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", 384, "mean", ""),
    "bge": ("BAAI/bge-large-en-v1.5", 512, "cls", ""),
    "e5": ("intfloat/e5-large-v2", 512, "mean", "query: "),
}
NLI_REPO = "cross-encoder/nli-roberta-base"


def metric_names(res):
    return [k for k in res if isinstance(res[k], list) and k != "prompt_ids"]


def pair(path_a, path_b):
    A, B = torch.load(path_a), torch.load(path_b)
    assert A["prompt_ids"] == B["prompt_ids"], "the two files used different prompts"
    print(f"B minus A, paired over {len(A['prompt_ids'])} prompts\n   A = {path_a}\n   B = {path_b}")
    for m in metric_names(A):
        if m in B:
            d = np.asarray(B[m]) - np.asarray(A[m])
            print(f"   {m:10s} A {np.mean(A[m]):.4f} | B {np.mean(B[m]):.4f} | B-A {fmt(d)} ({int((d > 0).sum())}/{len(d)} prompts B>A)")


class Embedder:
    def __init__(self, name, dev):
        from transformers import AutoModel, AutoTokenizer

        repo, self.max_len, self.pool, self.prefix = EMBEDDERS[name]
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModel.from_pretrained(repo).to(dev).eval()

    @torch.no_grad()
    def __call__(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            t = self.tok([self.prefix + x for x in texts[i:i + bs]], padding=True, truncation=True,
                         max_length=self.max_len, return_tensors="pt").to(self.dev)
            h = self.model(**t).last_hidden_state.float()
            if self.pool == "cls":
                v = h[:, 0]
            else:
                msk = t["attention_mask"].unsqueeze(-1).float()
                v = (h * msk).sum(1) / msk.sum(1).clamp(min=1e-9)
            out.append(F.normalize(v, dim=-1))
        return torch.cat(out)


class NLI:
    def __init__(self, dev):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(NLI_REPO)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_REPO).to(dev).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        print(f"NLI labels: {labels}", flush=True)
        self.ent, self.con = labels["entailment"], labels["contradiction"]

    @torch.no_grad()
    def __call__(self, premises, hypotheses, bs=64):
        """Returns (P(entail), P(contradict)) on the CPU."""
        ent, con = [], []
        for i in range(0, len(premises), bs):
            t = self.tok(premises[i:i + bs], hypotheses[i:i + bs], padding=True, truncation=True,
                         max_length=512, return_tensors="pt").to(self.dev)
            p = F.softmax(self.model(**t).logits.float(), dim=-1)
            ent.append(p[:, self.ent].cpu())
            con.append(p[:, self.con].cpu())
        return torch.cat(ent), torch.cat(con)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, metavar=("A.pt", "B.pt"), help="compare two saved scorings, then exit")
    p.add_argument("--shuffle", help="path to the train *_shuffle_idx.npy")
    p.add_argument("--evals", nargs="+", help="eval_grpo.py outputs without .pt, e.g. eval1k-lam0-t1.0")
    p.add_argument("--tok-dir", default="hf-eleuther-143000")
    p.add_argument("--scorers", nargs="+", default=["mpnet", "bge", "e5", "nli"])
    a = p.parse_args()
    if a.pair:
        pair(*a.pair)
        return
    assert a.shuffle and a.evals, "--shuffle and --evals are required"

    from transformers import AutoTokenizer

    from megatron.data.indexed_dataset import make_dataset
    from megatron.grpo import _to_text

    # same reader as tools/eval_grpo.py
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
    scorers = {n: (NLI(dev) if n == "nli" else Embedder(n, dev)) for n in a.scorers}

    truth_txt, truth_key = None, None
    for ev in a.evals:
        E = torch.load(ev + ".pt", map_location="cpu")
        samples = E["samples"]  # [n, G, L]
        n, G, L = samples.shape
        if truth_key != E["prompt_ids"]:
            truth_key = E["prompt_ids"]
            truth_txt = [_to_text(tok, sample(i)[2049 - L:].tolist(), "newline") for i in truth_key]
        wrong_txt = truth_txt[1:] + truth_txt[:1]  # the next prompt's continuation, as e_t.roll(-1, 0) in eval_grpo.py
        s_txt = [_to_text(tok, samples[k, g].tolist(), "newline") for k in range(n) for g in range(G)]

        res = {"prompt_ids": E["prompt_ids"], "hf_dir": E["hf_dir"], "temperature": E["temperature"]}
        for name, sc in scorers.items():
            if name == "nli":
                prem = [t for t in truth_txt for _ in range(G)]
                prem_w = [t for t in wrong_txt for _ in range(G)]
                ent, con = sc(prem, s_txt)
                ent_w, con_w = sc(prem_w, s_txt)
                own = (ent - con).view(n, G).mean(1)
                wrong = (ent_w - con_w).view(n, G).mean(1)
                res["nli_con"] = con.view(n, G).mean(1).tolist()
            else:
                e_s = sc(s_txt).view(n, G, -1)
                e_t = sc(truth_txt)
                own = (e_s * e_t.unsqueeze(1)).sum(-1).mean(1).cpu()
                wrong = (e_s * e_t.roll(-1, 0).unsqueeze(1)).sum(-1).mean(1).cpu()
            res[name] = own.tolist()
            res[name + "_wrong"] = wrong.tolist()
            res[name + "_spec"] = (own - wrong).tolist()
            print(f"{ev}: {name} done", flush=True)
        if "mpnet" in res and "mpnet" in E:
            gap = float(np.abs(np.asarray(res["mpnet"]) - np.asarray(E["mpnet"])).max())
            print(f"{ev}: check against the saved mpnet: largest per-prompt gap {gap:.6f} (expected about 0)", flush=True)

        out = "rescore-" + os.path.basename(ev).replace("eval1k-", "")
        torch.save(res, out + ".pt")
        lines = [f"{E['hf_dir']} | temperature {E['temperature']} | {n} prompts x {G} samples"]
        lines += [f"   {m:10s} {fmt(res[m])}" for m in metric_names(res)]
        with open(out + ".txt", "w") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
