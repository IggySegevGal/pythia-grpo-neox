# What are the top tokens in two saved eval_facts.py results? No GPU; reads the .pt files and the tokenizer only.
# A top token is "generic" if it is in the fixed GENERIC list or has no letter or digit (punctuation, newline).
# A generic top token is a grammatical continuation, not a wrong fact, so it should not count as a false claim.
# It answers: how much of top1, conf_wrong and the confidence change between A and B comes from generic tokens?
#
#   python tools/inspect_top_tokens.py eval-facts-lam0.pt eval-facts-lam0.2.pt --data counterfact.json
import argparse
import json

import numpy as np
import torch

from eval_facts import ece, fmt

# fixed before looking at any top token; do not tune it to the results
GENERIC = set("""
the a an this that these those his her its their our my your some any all no not one two first
in on at of to for from by with as about into over under after before between during near
and or but if than so because is was are were be been being has have had will would can could may might
do does did he she it they we you i who which what when where there here also only very more most
's called known located based born made used
""".split())


def is_generic(text):
    t = text.strip().lower()
    return t in GENERIC or not any(c.isalnum() for c in t)


def describe(name, R, gen):
    top1, conf, wrong = (np.asarray(R[m]) for m in ("top1", "confidence", "conf_wrong"))
    print(f"\n== {name}: {R['hf_dir']}")
    print(f"   generic top token on {gen.mean() * 100:.1f}% of facts")
    for label, s in (("generic", gen), ("content", ~gen)):
        if s.any():
            print(f"   {label}: {int(s.sum())} facts | top1 {top1[s].mean():.4f} | mean confidence {conf[s].mean():.4f} | "
                  f"confidently wrong {wrong[s].mean():.4f} | ece {ece(conf[s], top1[s]):.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a", metavar="A.pt")
    p.add_argument("b", metavar="B.pt")
    p.add_argument("--data", help="counterfact.json, to print example facts")
    p.add_argument("--tok-dir", default="hf-eleuther-143000")
    p.add_argument("--n-top", type=int, default=25)
    p.add_argument("--n-examples", type=int, default=10)
    a = p.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tok_dir)
    A, B = torch.load(a.a), torch.load(a.b)
    assert A["case_ids"] == B["case_ids"], "the two evaluations used different facts"
    n = len(A["case_ids"])
    ta, tb = np.asarray(A["top_id"]), np.asarray(B["top_id"])
    text = {int(t): tok.decode([int(t)]) for t in np.unique(np.concatenate([ta, tb]))}
    ga = np.array([is_generic(text[int(t)]) for t in ta])
    gb = np.array([is_generic(text[int(t)]) for t in tb])

    describe("A", A, ga)
    describe("B", B, gb)

    for name, tops in (("A", ta), ("B", tb)):
        ids, counts = np.unique(tops, return_counts=True)
        order = np.argsort(-counts)[: a.n_top]
        print(f"\n== most common top tokens, {name} (* = generic)")
        print("   " + " | ".join(f"{text[int(ids[i])]!r}{'*' if is_generic(text[int(ids[i])]) else ''} {counts[i] / n * 100:.1f}%" for i in order))

    print(f"\n== B minus A, paired over {n} facts")
    print(f"   generic top token        {fmt(gb.astype(float) - ga.astype(float))}")
    ca, cb = np.asarray(A["confidence"]), np.asarray(B["confidence"])
    wa, wb = np.asarray(A["conf_wrong"]), np.asarray(B["conf_wrong"])
    print(f"   confidently wrong, content top token only  {fmt(wb * ~gb - wa * ~ga)} (A {(wa * ~ga).mean():.4f} | B {(wb * ~gb).mean():.4f})")
    print(f"   confidently wrong, generic top token only  {fmt(wb * gb - wa * ga)} (A {(wa * ga).mean():.4f} | B {(wb * gb).mean():.4f})")
    d = cb - ca
    print(f"   confidence change {d.mean():+.4f}, split by the kind of A's and B's top token (contributions add up to it):")
    for la, sa in (("generic", ga), ("content", ~ga)):
        for lb, sb in (("generic", gb), ("content", ~gb)):
            s = sa & sb
            if s.any():
                print(f"      {la:7s} -> {lb:7s} {int(s.sum()):6d} facts | mean change {d[s].mean():+.4f} | contribution {d[s].sum() / n:+.4f}")

    if a.data:
        with open(a.data) as f:
            prompts = {}
            for r in json.load(f):
                rw = r["requested_rewrite"]
                prompts[r["case_id"]] = (rw["prompt"].replace("{}", rw["subject"]), rw["target_true"]["str"])
        ids = np.flatnonzero((wb > 0) & ~gb)
        pick = np.random.default_rng(1234).permutation(ids)[: a.n_examples]
        print(f"\n== {len(pick)} random confidently wrong facts with a content top token, B ({len(ids)} in total)")
        for i in pick:
            q, true = prompts[A["case_ids"][i]]
            print(f"   {q!r} -> top {text[int(tb[i])]!r} ({cb[i]:.2f}), true {true!r}")


if __name__ == "__main__":
    main()
