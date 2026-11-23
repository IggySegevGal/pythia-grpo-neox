# Loss of a frozen (never-updated) HF model on the exact training batches GPT-NeoX used at given steps.
# Subtracting it from a run's per-step lm_loss removes batch difficulty ("excess loss").
# Run inside pythia:flash from /gpt-neox on 1 GPU:
#   python tools/frozen_ref.py --shuffle <..._train_0_indexmap_..._shuffle_idx.npy> --start 143001 --end 143300 --out frozen.txt
# The shuffle path is printed in a training log: grep "loading shuffle-idx mapping from" pilot-l0.txt (first match = train).
# Step N reads global samples (N-1)*batch ... N*batch-1, as NeoX's sequential sampler does (single train dataset, weight 1).
# Check: step 143001 should give ~2.6227 (the lm_loss every run logs at 143001).
import argparse
import os
import time

import numpy as np
import torch
from transformers import GPTNeoXForCausalLM

from megatron.data.indexed_dataset import make_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shuffle", required=True, help="path to the train *_shuffle_idx.npy")
    p.add_argument("--hf-dir", default="hf-eleuther-143000")
    p.add_argument("--start", type=int, required=True, help="first step (inclusive)")
    p.add_argument("--end", type=int, required=True, help="last step (inclusive)")
    p.add_argument("--batch", type=int, default=1024, help="sequences per step (train_batch_size)")
    p.add_argument("--chunk", type=int, default=8, help="sequences per forward pass")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    stem = a.shuffle[: -len("_shuffle_idx.npy")]
    prefix = stem.split("_train_0_indexmap")[0]
    doc_idx = np.load(stem + "_doc_idx.npy", allow_pickle=True, mmap_mode="r")
    sample_idx = np.load(stem + "_sample_idx.npy", allow_pickle=True, mmap_mode="r")
    shuffle_idx = np.load(stem + "_shuffle_idx.npy", allow_pickle=True, mmap_mode="r")
    data = make_dataset(prefix, "mmap", True)

    def sample(i):
        # same as GPT2Dataset.__getitem__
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

    model = GPTNeoXForCausalLM.from_pretrained(a.hf_dir, torch_dtype=torch.float16).cuda().eval()

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {int(line.split()[0]) for line in f if line.strip()}
    with open(a.out, "a") as out:
        for step in range(a.start, a.end + 1):
            if step in done:
                continue
            t0 = time.time()
            base = (step - 1) * a.batch
            loss_sum, n_tok = 0.0, 0
            for c in range(0, a.batch, a.chunk):
                x = torch.from_numpy(np.stack([sample(base + c + j) for j in range(a.chunk)])).cuda()
                with torch.no_grad():
                    logits = model(x[:, :-1]).logits.float()
                    loss_sum += torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum"
                    ).item()
                n_tok += x[:, 1:].numel()
                del logits
            out.write(f"{step} {loss_sum / n_tok:.6f}\n")
            out.flush()
            print(f"{step} {loss_sum / n_tok:.6f}  ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
