# Same-relation fact test of one HF model on CounterFact: among the answers of this fact's relation, is the true one ranked first?
# Example: "The mother tongue of Danielle Darrieux is" -> rank French, English, Russian, ... (answers of relation P103), so
# grammar words like " the" cannot win. Candidates = single-token true or false endings seen in that relation.
# Temperature cannot change the ranking. No sampling, so every number is deterministic.
#
# Fixed before any result was seen (2026-11-04):
#   main metric  = rel_top1 on the main prompts, lam0 vs lam0.2, judged by McNemar z and against the noise ruler (official vs lam0)
#   confirmation = para_margin, the +0.025 margin gain of eval_facts.py on prompts that test has not used (same facts, new wording)
#
# Per fact: rel_top1, rel_rr (1 / rank of the true answer), rel_p (true answer's share of the candidates' probability), margin,
# prefer_true, and the same on the paraphrases (para_*, averaged over the fact's paraphrases).
#
# Evaluate (1 GPU, inside pythia:flash from /gpt-neox):
#   python tools/eval_relation.py --data counterfact.json --hf-dir hf-long4c-lam0.2 --out eval-rel-lam0.2
# Paired comparison of two evaluations on the same facts (no GPU):
#   python tools/eval_relation.py --pair eval-rel-lam0.pt eval-rel-lam0.2.pt
import argparse
import json
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from eval_facts import fmt

METRICS = ["rel_top1", "rel_rr", "rel_p", "margin", "prefer_true",
           "para_rel_top1", "para_rel_rr", "para_rel_p", "para_margin", "para_prefer_true"]


def flips(name, a, b):
    only_b, only_a = int((b > a).sum()), int((a > b).sum())
    z = (only_b - only_a) / np.sqrt(max(only_b + only_a, 1))
    print(f"   {name} flips: only B right {only_b} | only A right {only_a} | z = {z:+.2f} (McNemar, |z| > 1.96 ~ p < 0.05)")


def pair(path_a, path_b):
    A, B = torch.load(path_a), torch.load(path_b)
    assert A["case_ids"] == B["case_ids"], "the two evaluations used different facts"
    print(f"B minus A, paired over {len(A['case_ids'])} facts\n   A = {path_a}\n   B = {path_b}")
    for m in METRICS:
        d = np.asarray(B[m]) - np.asarray(A[m])
        print(f"   {m:17s} A {np.mean(A[m]):.4f} | B {np.mean(B[m]):.4f} | B-A {fmt(d)}")
    flips("rel_top1", np.asarray(A["rel_top1"]), np.asarray(B["rel_top1"]))
    same = int((np.asarray(A["top_cand"]) == np.asarray(B["top_cand"])).sum())
    print(f"   same top candidate on {same}/{len(A['case_ids'])} facts")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=2, metavar=("A.pt", "B.pt"), help="compare two saved evaluations, then exit")
    p.add_argument("--data", help="path to counterfact.json")
    p.add_argument("--hf-dir")
    p.add_argument("--tok-dir", default="hf-eleuther-143000")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--min-cands", type=int, default=5, help="skip relations with fewer candidate answers")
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

    def one_token(s):
        t = tok.encode(" " + s, add_special_tokens=False)
        return t[0] if len(t) == 1 else None

    cands = {}
    for r in records:
        rw = r["requested_rewrite"]
        for key in ("target_true", "target_new"):
            t = one_token(rw[key]["str"])
            if t is not None:
                cands.setdefault(rw["relation_id"], set()).add(t)
    cands = {k: sorted(v) for k, v in cands.items() if len(v) >= a.min_cands}

    facts = []
    for r in records:
        rw = r["requested_rewrite"]
        t, w = one_token(rw["target_true"]["str"]), one_token(rw["target_new"]["str"])
        if t is not None and w is not None and t != w and rw["relation_id"] in cands:
            facts.append({"case_id": r["case_id"], "rel": rw["relation_id"], "true": t, "false": w,
                          "ids": tok.encode(rw["prompt"].replace("{}", rw["subject"]), add_special_tokens=False),
                          "para": [tok.encode(q.rstrip(), add_special_tokens=False) for q in r["paraphrase_prompts"]]})
    n = len(facts)
    assert all(x["para"] for x in facts), "a fact has no paraphrase prompts"
    r0 = records[0]
    print(f"{n} of {len(records)} facts | {len(cands)} relations | candidates per relation: "
          f"min {min(map(len, cands.values()))}, median {int(np.median(list(map(len, cands.values()))))}, max {max(map(len, cands.values()))}", flush=True)
    print(f"format check: paraphrase {r0['paraphrase_prompts'][0]!r}", flush=True)
    # what a model scores with no knowledge of the subject: guessing at random, or always the relation's commonest answer
    chance = float(np.mean([1.0 / len(cands[x["rel"]]) for x in facts]))
    common = {k: Counter(x["true"] for x in facts if x["rel"] == k).most_common(1)[0][0] for k in cands}
    majority = float(np.mean([x["true"] == common[x["rel"]] for x in facts]))
    print(f"baselines for rel_top1: random guess {chance:.4f} | always the relation's commonest answer {majority:.4f}", flush=True)

    model = GPTNeoXForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float32).to(dev).eval()
    suppress = list(range(len(tok), model.config.vocab_size))
    tensors = {k: torch.tensor(v, device=dev) for k, v in cands.items()}

    res = {m: [0.0] * n for m in METRICS}
    res["top_cand"] = [0] * n
    para_n = [0] * n
    # same-length batches, so no padding can affect the last position
    by_len = {}
    for i, x in enumerate(facts):
        by_len.setdefault(len(x["ids"]), []).append((i, False, x["ids"]))
        for q in x["para"]:
            by_len.setdefault(len(q), []).append((i, True, q))
    for rows in by_len.values():
        for s in range(0, len(rows), a.batch):
            b = rows[s:s + a.batch]
            with torch.no_grad():
                logits = model(torch.tensor([r[2] for r in b], device=dev)).logits[:, -1].float()
                logits[:, suppress] = float("-inf")
                lp = F.log_softmax(logits / a.temperature, dim=-1)
            for j, (i, is_para, _) in enumerate(b):
                x = facts[i]
                c = tensors[x["rel"]]
                lc = lp[j, c]
                lt, lf = float(lp[j, x["true"]]), float(lp[j, x["false"]])
                rank = 1 + int((lc > lt).sum())  # a tie counts for the true answer
                share = float((lt - torch.logsumexp(lc, 0)).exp())
                pre = "para_" if is_para else ""
                res[pre + "rel_top1"][i] += float(rank == 1)
                res[pre + "rel_rr"][i] += 1.0 / rank
                res[pre + "rel_p"][i] += share
                res[pre + "margin"][i] += lt - lf
                res[pre + "prefer_true"][i] += float(lt > lf)
                if is_para:
                    para_n[i] += 1
                else:
                    res["top_cand"][i] = int(c[lc.argmax()])
    for m in METRICS:
        if m.startswith("para_"):
            res[m] = [v / k for v, k in zip(res[m], para_n)]

    res.update({"case_ids": [x["case_id"] for x in facts], "rel": [x["rel"] for x in facts],
                "hf_dir": a.hf_dir, "temperature": a.temperature})
    torch.save(res, a.out + ".pt")
    lines = [f"{a.hf_dir} | temperature {a.temperature} | {n} facts | baselines: random {chance:.4f}, commonest answer {majority:.4f}"]
    lines += [f"   {m:17s} {fmt(res[m])}" for m in METRICS]
    with open(a.out + ".txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
