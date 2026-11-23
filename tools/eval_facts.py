# Fact-completion test of one HF model on CounterFact (Meng et al. 2022): is the true ending ranked first?
# Keeps the facts whose true and false endings are both a single token, so temperature cannot change the top-1 answer.
# Main metric: top1 = the true token is the model's most likely next token. No sampling, so every number is deterministic.
# Per fact it stores: top1, prefer_true (true beats false), margin = logp(true) - logp(false), logp_true, p_true,
# confidence = probability of the top token, conf_wrong = confidence >= 0.5 and the top token is not the true one.
#
# Evaluate (1 GPU, inside pythia:flash from /gpt-neox):
#   python tools/eval_facts.py --data counterfact.json --hf-dir hf-long4c-lam0.2 --out eval-facts-lam0.2
# -> eval-facts-lam0.2.pt (per-fact values) and eval-facts-lam0.2.txt (means +- standard error over facts).
# Paired comparison of two evaluations on the same facts (no GPU):
#   python tools/eval_facts.py --pair eval-facts-lam0.pt eval-facts-lam0.2.pt
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

METRICS = ["top1", "prefer_true", "margin", "logp_true", "p_true", "confidence", "conf_wrong"]


def fmt(x):
    x = np.asarray(x, dtype=np.float64)
    return f"{x.mean():+.4f} +- {x.std(ddof=1) / np.sqrt(len(x)):.4f}"


def ece(confidence, correct, bins=10):
    """Expected calibration error: mean |accuracy - confidence| over equal-width confidence bins, weighted by bin size."""
    c, k = np.asarray(confidence), np.asarray(correct, dtype=np.float64)
    ids = np.minimum((c * bins).astype(int), bins - 1)
    return sum((ids == b).mean() * abs(k[ids == b].mean() - c[ids == b].mean()) for b in range(bins) if (ids == b).any())


def pair(path_a, path_b):
    A, B = torch.load(path_a), torch.load(path_b)
    assert A["case_ids"] == B["case_ids"], "the two evaluations used different facts"
    print(f"B minus A, paired over {len(A['case_ids'])} facts\n   A = {path_a}\n   B = {path_b}")
    for m in METRICS:
        d = np.asarray(B[m]) - np.asarray(A[m])
        print(f"   {m:12s} A {np.mean(A[m]):.4f} | B {np.mean(B[m]):.4f} | B-A {fmt(d)}")
    a, b = np.asarray(A["top1"]), np.asarray(B["top1"])
    only_b, only_a = int((b > a).sum()), int((a > b).sum())
    z = (only_b - only_a) / np.sqrt(max(only_b + only_a, 1))
    print(f"   top1 flips: only B right {only_b} | only A right {only_a} | z = {z:+.2f} (McNemar, |z| > 1.96 ~ p < 0.05)")
    print(f"   same top token on {int((np.asarray(A['top_id']) == np.asarray(B['top_id'])).sum())}/{len(a)} facts")
    print(f"   ece          A {ece(A['confidence'], A['top1']):.4f} | B {ece(B['confidence'], B['top1']):.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, metavar=("A.pt", "B.pt"), help="compare two saved evaluations, then exit")
    p.add_argument("--data", help="path to counterfact.json")
    p.add_argument("--hf-dir")
    p.add_argument("--tok-dir", default="hf-eleuther-143000")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--out")
    a = p.parse_args()
    if a.pair:
        pair(*a.pair)
        return
    assert a.data and a.hf_dir and a.out, "--data, --hf-dir and --out are required"

    from transformers import AutoTokenizer, GPTNeoXForCausalLM

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(a.tok_dir)
    with open(a.data) as f:
        records = json.load(f)

    facts = []
    for r in records:
        rw = r["requested_rewrite"]
        t = tok.encode(" " + rw["target_true"]["str"], add_special_tokens=False)
        w = tok.encode(" " + rw["target_new"]["str"], add_special_tokens=False)
        if len(t) == 1 and len(w) == 1 and t != w:
            ids = tok.encode(rw["prompt"].replace("{}", rw["subject"]), add_special_tokens=False)
            facts.append({"case_id": r["case_id"], "ids": ids, "true": t[0], "false": w[0]})
    print(f"{len(facts)} of {len(records)} facts have single-token endings", flush=True)
    r0 = records[0]["requested_rewrite"]
    print(f"format check: {r0['prompt'].replace('{}', r0['subject'])!r} -> true {r0['target_true']['str']!r}, false {r0['target_new']['str']!r}", flush=True)

    model = GPTNeoXForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float32).to(dev).eval()
    suppress = list(range(len(tok), model.config.vocab_size))

    # same-length batches, so no padding can affect the last position
    by_len = {}
    for i, x in enumerate(facts):
        by_len.setdefault(len(x["ids"]), []).append(i)
    n = len(facts)
    res = {m: [0.0] * n for m in METRICS}
    res["top_id"] = [0] * n
    for idx in by_len.values():
        for s in range(0, len(idx), a.batch):
            b = idx[s:s + a.batch]
            with torch.no_grad():
                x = torch.tensor([facts[i]["ids"] for i in b], device=dev)
                logits = model(x).logits[:, -1].float()
                logits[:, suppress] = float("-inf")
                lp = F.log_softmax(logits / a.temperature, dim=-1)
            conf, top = lp.max(-1)
            for j, i in enumerate(b):
                lt, lf = float(lp[j, facts[i]["true"]]), float(lp[j, facts[i]["false"]])
                right = int(top[j]) == facts[i]["true"]
                c = float(conf[j].exp())
                res["top1"][i] = float(right)
                res["prefer_true"][i] = float(lt > lf)
                res["margin"][i] = lt - lf
                res["logp_true"][i] = lt
                res["p_true"][i] = float(np.exp(lt))
                res["confidence"][i] = c
                res["conf_wrong"][i] = float(c >= 0.5 and not right)
                res["top_id"][i] = int(top[j])

    res.update({"case_ids": [x["case_id"] for x in facts], "hf_dir": a.hf_dir, "temperature": a.temperature})
    torch.save(res, a.out + ".pt")
    lines = [f"{a.hf_dir} | temperature {a.temperature} | {n} facts"]
    lines += [f"   {m:12s} {fmt(res[m])}" for m in METRICS]
    lines += [f"   ece          {ece(res['confidence'], res['top1']):.4f}"]
    with open(a.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
